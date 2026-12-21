"""
Snakemake Workflow Generation Module

This module handles the generation and execution of Snakemake workflows for
TRITON-SWMM simulations. It provides a clean interface for creating workflow
files and submitting them to either local or SLURM execution environments.

Key Components:
- SnakemakeWorkflowBuilder: Main class for workflow generation and submission
- SensitivityAnalysisWorkflowBuilder: Specialized builder for sensitivity analysis workflows
"""

import datetime
import json
import logging
import math
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

import yaml

from hhemt.adapters import _swmm_family, registry
from hhemt.config.analysis import ClearRawValue, ordered_adapter_keys
from hhemt.config.hpc_system import (
    resolve_additional_modules,
    resolve_container_spec,
    resolve_gpu_target,
    resolve_gpus_per_node,
    system_directory_bind,
)
from hhemt.config.report import REPORT_FORMAT_MARKER
from hhemt.constants import consolidate_experiment_flag, model_type_from_flag_name
from hhemt.exceptions import ConfigurationError, WorkflowError, WorkflowPlanningError
from hhemt.orchestration import resolve_execution_locus
from hhemt.report_plot_ids import (
    _OUTPUT_EXT_BY_RENDERER,
    LABEL_GLOBALS_BLOCK,
)
from hhemt.report_plot_ids import (
    output_ext_for as _output_ext_for,
)
from hhemt.report_plot_ids import (
    plot_output_template as _plot_output_template,
)
from hhemt.report_renderers._figure_emission import format_sources_rst
from hhemt.scenario_records import MemberRemovedError, all_members_for_reading_of
from hhemt.sif.identity import resolve_sif

# SLURM-liveness primitives live in the leaf module so wait_for_sentinel_runner
# can import them without importing this Snakemake-builder surface. Re-exported
# here for backward compatibility — every existing _slurm_job_is_live /
# _sacct_states_batched / _SACCT_DEAD_STATES reference resolves unchanged.
from hhemt.slurm_liveness import (  # noqa: F401
    _SACCT_DEAD_STATES,
    _sacct_states_batched,
    _slurm_job_is_live,
)
from hhemt.summary_paths import (  # noqa: F401  (re-export shims under the historical private names)
    _SUMMARY_STEMS_BY_MODEL,
)
from hhemt.summary_paths import (
    analysis_summaries_complete as _analysis_summaries_complete,
)
from hhemt.summary_paths import (  # noqa: F401  (re-export shim under the historical private name)
    scenario_summaries_present as _scenario_summaries_present,
)
from hhemt.utils import fast_rmtree, select_regenerable_figures, write_resolved_clear_raw_record

if TYPE_CHECKING:
    from .analysis import TRITONSWMM_analysis
    from .orchestration import RunOverrides
    from .sensitivity_analysis import TRITONSWMM_sensitivity_analysis


from dataclasses import dataclass

# Seconds between DU-guard statvfs polls. A module CONSTANT and
# not a config field: a knob that is inert whenever the feature is off is a knob
# nobody can tune meaningfully.
_DU_POLL_INTERVAL_S = 60

# Sentinel env var: when set to "1", _check_and_clear_snakemake_lock silently
# rmtrees .snakemake/locks/ and .snakemake/incomplete/ before every snakemake
# invocation instead of prompting the user. The tests/conftest.py session
# fixture sets this for the duration of every pytest run; production / CLI
# invocations leave it unset so the existing interactive prompt remains the
# default path. Centralized as a constant so the fixture, the helper, and the
# unit test all agree without a hand-synced string literal.
_NON_INTERACTIVE_LOCK_CLEAR_ENV = "HHEMT_TEST_NON_INTERACTIVE_LOCK_CLEAR"

logger = logging.getLogger(__name__)

# The report config given at run entry, written beside the generated Snakefile.
RUN_ENTRY_REPORT_CONFIG_FILE = "report_config_run_entry.yaml"

#: BLAS and OpenMP thread-count variables that every Snakemake launch defaults to 1.
#:
#: Snakemake imports numpy and pandas, and it is the ``sbatch`` caller, so a numpy that
#: starts one BLAS thread per core on a login node or in a 1-CPU orchestrator job
#: oversubscribes that host and gets the orchestrator throttled or killed. The
#: snakemake-executor-plugin-slurm submits every job with ``--export=ALL`` and hhemt starts
#: Snakemake with no ``env=`` of its own, so these values also reach every submitted job and
#: jobstep. That is accepted: the cost is at most one BLAS thread on the 1- and 2-CPU
#: non-simulation rules, and the solver builds its own ``env`` with explicit OMP settings
#: in ``run_simulation.prepare_simulation_command``. Deliberately NOT a design that spares
#: the jobs: no environment layer can protect Snakemake while sparing what it submits.
SNAKEMAKE_THREAD_GUARD_VARS: tuple[str, ...] = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
)

#: The shell form of the guard for the emitted scripts that start Snakemake behind an
#: ``env`` prefix. ``${VAR:-1}`` keeps a value the user exported, as
#: ``snakemake_thread_guard_assignments`` does for a launch from Python.
_SNAKEMAKE_THREAD_GUARD_SHELL_ASSIGNMENTS = " ".join(f'{_var}="${{{_var}:-1}}"' for _var in SNAKEMAKE_THREAD_GUARD_VARS)


def snakemake_thread_guard_assignments(environ: Mapping[str, str] | None = None) -> list[str]:
    """Return the ``VAR=1`` words that default Snakemake's thread counts, for an ``env`` prefix.

    One word per variable of ``SNAKEMAKE_THREAD_GUARD_VARS`` that is unset or empty in
    ``environ`` (default ``os.environ``), which is the ``${VAR:-1}`` rule the emitted scripts
    use, so a value the user exported is never overridden and contributes no word.

    The guard travels as an ``env`` prefix on the command and not as a change to this
    process's ``os.environ``. A notebook has usually imported numpy before it calls hhemt, so
    setting ``os.environ`` would not reach that numpy, and it would silently change the thread
    count of every later numpy call in the user's own session. A prefix reaches only the
    Snakemake child.
    """
    env = os.environ if environ is None else environ
    return [f"{var}=1" for var in SNAKEMAKE_THREAD_GUARD_VARS if not env.get(var)]


def _shape_report_cfg(analysis):
    """The report config that fixes the shape of a generated Snakefile.

    The run-entry snapshot (``_cfg_report``, set by ``analysis.run()`` from its
    ``report_config`` argument or from ``cfg_analysis.report``) comes first, as in rule
    selection; ``cfg_analysis.report`` serves the generate-without-run() paths. The plot output
    extension, the render targets and the sensitivity plot wildcards read this config, so one
    report config governs a run from rule selection to the last plot.
    """
    return getattr(analysis, "_cfg_report", None) or analysis.cfg_analysis.report


@dataclass(frozen=True)
class ResolvedForceRerunSpec:
    """Post-resolution force_rerun target set, ready for filesystem globbing.

    The orchestrator resolves event_iloc integers to event_id slugs BEFORE
    constructing this spec (per V0001's stable event-slug invariant); the
    builder helper consumes only slugs/member_ids. The ``scope`` field names which
    axis the ``tokens`` index into, eliminating the same-type-different-content
    failure mode where ints could be either user-supplied event_ilocs or
    already-resolved slug strings.
    """

    scope: Literal["all", "none", "member", "event"]
    tokens: tuple[str, ...]  # () for "all"/"none"; member_id strings for "member"; event_id slugs for "event"
    # REQUIRED, deliberately no default. A default would let every construction site keep
    # "simulate" without saying so, which is exactly the silence this field exists to end:
    # the axis was declared in config and honoured by the actuator, and dropped here.
    stage: Literal["simulate", "process", "consolidate", "render"]
    # REQUIRED for the same reason `stage` is, and the reasoning transfers exactly rather
    # than by analogy. The hazard the rule above names is a user-declared axis dropped at
    # the RESOLVER -- not a behaviour change -- and with `models` declared on the public
    # `ForceRerunSpec` that drop is available, its consequence being a model arm
    # invalidated that nobody asked to touch. A default of "every enabled model" would
    # also be the most aggressive value applied silently, which is the same shape as
    # `stage`'s "simulate". The PUBLIC model defaults; this one does not. That split is
    # already this pair's pattern for `stage`.
    #
    # Resolved to a concrete tuple by `_build_force_rerun_spec`, the SINGLE resolution
    # point, so the three consumers never re-derive "all enabled".
    models: tuple[str, ...]


@dataclass(frozen=True)
class SnakemakeDiagnostics:
    """Diagnostic flags that travel together to a snakemake CLI call.

    Grouped so each facade layer adds one kwarg rather than several, keeping
    the 19-kwarg submit_workflow signature manageable. Default-constructed
    instance matches prior behavior: no ``--verbose``, no log capture
    (``--printshellcmds`` remains unconditional outside this dataclass).

    The ``reason`` field is kept so callers that already pass it keep working,
    but on its own it emits nothing against snakemake 8/9 — the standalone
    ``--reason`` CLI flag was removed in snakemake 8; per-job rerun reasons
    are now emitted automatically when ``--verbose`` is set. Setting
    ``reason=True`` therefore implies ``verbose=True`` to preserve intent
    without invoking the removed flag.
    """

    verbose: bool = False
    reason: bool = False
    log_path: Path | None = None

    @property
    def emit_verbose(self) -> bool:
        """True iff a --verbose flag should be appended (folds the reason
        intent into verbose since standalone --reason was removed in
        snakemake 8)."""
        return self.verbose or self.reason


@dataclass(frozen=True)
class RuleEmissionContext:
    """Per-Snakefile-emission state shared across plot-rule, render-report, and
    rule-all helpers.

    Constructed by ``SnakemakeWorkflowBuilder._make_rule_emission_context()``
    (source-side) and ``bundle.snakefile_generator._make_rule_emission_context()``
    (consume-side). The two sites differ only in which path prefixes they
    supply: source-side passes absolute HPC paths; consume-side passes
    bundle-root-relative paths.

    Attributes
    ----------
    python_executable : str
        Interpreter for shell-block commands.
    log_dir_rel : str
        Snakefile-relative log dir (e.g. ``"logs/plots"`` source-side,
        ``"_logs/plots"`` consume-side).
    conda_env_path : str
        Path to the conda env yaml referenced by rules' ``conda:`` directive.
        Source-side: absolute path under the toolkit checkout. Consume-side:
        empty string (consume-side does not invoke ``--use-conda``).
    config_args_str : str
        Pre-formatted ``--system-config X --analysis-config Y`` shell-arg
        substring. Source-side absolute; consume-side bundle-relative
        (``--system-config cfg_system.yaml --analysis-config cfg_analysis.yaml``).
    is_sensitivity : bool
        Selects multi-sim vs. sensitivity-master rule-set shape.
    static_backend : Literal["matplotlib", "plotly"]
        Selects ``output_ext`` per renderer (".png" for matplotlib,
        ".html" for plotly chart figures so Snakemake's report engine
        dispatches via iframe instead of <img>). Required; no in-code default.
    report_tail_slurm_partition : str
        CPU processing partition the report-tail plot rules submit to under
        ``--executor slurm`` (source-side). Empty string on the consume side
        and in ``local`` mode — the plot rules then emit no ``slurm_partition``
        and inherit nothing (local ``--cores`` ignores it). Prevents the plot
        rules from inheriting the GPU ensemble partition from
        ``default-resources`` and being rejected/auto-cancelled on GPU-only
        partitions.
    """

    python_executable: str
    log_dir_rel: str
    conda_env_path: str
    config_args_str: str
    is_sensitivity: bool
    static_backend: Literal["matplotlib", "plotly"]
    report_tail_slurm_partition: str = ""
    model_arm: str = ""


@dataclass(frozen=True)
class RuleSpec:
    """Per-figure rule descriptor consumed by ``_emit_plot_rule``.

    Source-side ``_build_plot_rule_block_*`` methods construct this from
    analysis-instance state. Consume-side ``bundle.snakefile_generator``
    constructs it from bundle data (manifest sidecars + cfg files).

    Attributes
    ----------
    rule_name : str
        Snakemake rule name (e.g. ``"plot_system_overview"``).
    renderer_module : str
        First positional arg to ``python -m hhemt.report_renderers._cli``
        (e.g. ``"system_overview"``, ``"per_sim_peak_flood_depth"``).
    input_flags : tuple[str, ...]
        Snakefile ``input:`` entries (e.g. ``("_status/e_consolidate_complete.flag",)``).
    output_path_template : str
        Snakefile-relative output path with optional ``{output_ext}`` placeholder
        (resolved by ``_emit_plot_rule`` against ``ctx.static_backend``).
    source_paths : tuple[dict | str, ...]
        Rich form (``{"path": str, "variables": list[str]}``) when available;
        bare ``str`` accepted (``format_sources_rst`` degrades gracefully). The
        consume-side bundle generator passes ``list[str]`` from sidecar
        ``source_paths_relative``.
    wildcards : tuple[str, ...]
        Snakemake wildcards on the output path (e.g. ``("event_id",)`` for
        per-sim rules). Empty tuple for fixed-output rules.
    extra_cli_flags : tuple[str, ...]
        Extra shell-arg substrings (e.g. ``("--event-iloc {params.event_iloc}",)``).
    extra_params : tuple[tuple[str, str], ...]
        Extra ``params:`` block entries as ``(name, value_expr)`` pairs (e.g.
        ``(("event_iloc", "lambda wildcards: ILOC_BY_EVENT_ID[wildcards.event_id]"),)``).
    report_kwargs : dict[str, str] | None
        When non-None, wraps the first output in ``report(...)`` with these
        kwargs (``caption``, ``category``, ``labels``). None for rules that
        do not contribute to Snakemake's report engine.
    resources_yaml : str
        Pre-formatted YAML block for ``resources:`` (output of
        ``_build_resource_block`` on the source side; a small fixed block on
        the consume side).
    log_path_template : str
        Snakefile-relative log path with optional wildcards (e.g.
        ``"logs/plots/per_sim_{event_id}_peak_flood_depth.log"``).
    """

    rule_name: str
    renderer_module: str
    input_flags: tuple[str, ...]
    output_path_template: str
    source_paths: tuple
    wildcards: tuple[str, ...]
    extra_cli_flags: tuple[str, ...]
    extra_params: tuple[tuple[str, str], ...]
    report_kwargs: dict[str, str] | None
    resources_yaml: str
    log_path_template: str
    input_label: str = "consolidated"
    # Additional positional inputs emitted alongside the labeled `input_flags`.
    # Positional entries are emitted BEFORE labeled entries because Snakemake
    # parses the input: block as a Python function-call argument list and
    # "positional after keyword" is a SyntaxError.
    additional_inputs: tuple[str, ...] = ()
    # True when the caption's Sources block is read from the figure's own manifest at report
    # time instead of from `source_paths`.
    sources_from_manifest: bool = False


# _OUTPUT_EXT_BY_RENDERER, the canonical-plot-ID grammar
# (_plot_output_template), and _output_ext_for are the
# single source of truth for figure stems, lifted into the dedicated
# `report_plot_ids` module (the layout-relevant artifact; see
# _layout_relevant_files.yaml) and imported at module top. They remain
# accessible as workflow.* names so the bundle/reprocess generators' existing
# `from hhemt.workflow import _output_ext_for` keeps working.


def _resolve_rule_all_extensions(
    static_backend: Literal["matplotlib", "plotly"],
) -> dict[str, str]:
    """Return per-renderer extensions for rule_all / render_report inputs.

    `_emit_plot_rule` already resolves ext per-rule via `__OUTPUT_EXT__`
    substitution. The rule_all + render_report `input:` declarations must
    list the same backend-resolved extensions so Snakemake's DAG planner
    can match rule outputs to their consumers. Hardcoding `.png` here
    (the legacy state) breaks DAG-build when static_backend != matplotlib.
    """
    return {key: _output_ext_for(static_backend, key) for key in _OUTPUT_EXT_BY_RENDERER}


def _registry_report_kwargs(rule_name: str) -> dict[str, str]:
    """One rule's ``report(...)`` kwargs, SOURCED from the registry by rule name.

    Source-side builders previously hand-wrote byte-identical copies of these kwargs.
    Two failures came out of that: the `__MODEL_ARM_LABEL__` sentinel reached the BUNDLE
    path and not the MASTER path (three benchmarking goldens recaptured, zero models
    keys), and `a43c2822`'s user-defined event labels reached the registry and the bundle
    and never the source, so the cluster-rendered report shows raw ids for a feature that
    is merged and approved.

    Keyed on ``rule_name``, not ``renderer_module``: the per-sim-per-member builder emits rules
    named ``plot_per_sim_per_member_*`` whose renderer_module is ``per_sim_*``, so rule_name is
    the stable cross-reference (the same key `test_reporting_set_cosourcing` uses).

    Scans every registered set and requires UNANIMITY. Measured 2026-08-23: 0 of 22 distinct
    rule_names carry differing report_kwargs across the 7 registered sets (re-measured
    2026-08-31 after the `sensitivity` set was registered: 22 distinct rule_names, 0
    disagreements, unchanged because that set reuses the shared template objects
    `benchmarking` already contributes), so this is a
    well-defined lookup today; the assertion is what makes it fail loudly if that stops
    being true rather than silently picking whichever set was iterated first.

    Raises rather than falling back. A fallback to a local default would restore exactly
    the divergence this function exists to remove, and would do it silently.
    """
    from hhemt.report_renderers._reporting_sets import REPORTING_SETS, get_reporting_set

    found: list[dict[str, str]] = []
    for set_name in REPORTING_SETS:
        for sel in get_reporting_set(set_name).renderer_selection:
            for tpl in sel.rule_spec_template:
                if tpl.rule_name == rule_name:
                    found.append(dict(tpl.report_kwargs))
    if not found:
        raise RuntimeError(
            f"no registered reporting set carries a rule_spec_template for {rule_name!r}, "
            "so the source-side builder cannot source its report kwargs"
        )
    if any(f != found[0] for f in found):
        raise RuntimeError(
            f"registered reporting sets disagree on report_kwargs for {rule_name!r}: "
            f"{found!r}. A rule_name-keyed lookup is only well-defined under unanimity."
        )
    return found[0]


def _sources_rst_from_manifest(output_path) -> str:
    """Sources block for a figure, read from the ``<stem>.manifest.json`` beside it.

    Snakemake calls this while it builds the report, after the plot rule has written the
    figure and its manifest. When the manifest is not there yet (Snakemake also evaluates
    the parameter when it plans the run) or cannot be read, the block is empty.
    """
    import json
    import os

    manifest = os.path.splitext(str(output_path))[0] + ".manifest.json"
    try:
        with open(manifest, encoding="utf-8") as fh:
            paths = json.load(fh).get("source_paths_relative", [])
    except (OSError, ValueError, AttributeError):
        return ""
    return format_sources_rst(list(paths))


def _emit_plot_rule(spec: RuleSpec, ctx: RuleEmissionContext) -> str:
    """Emit a single Snakemake plot rule as a string.

    Assembled from a single f-string template. Per-spec variability
    (literal vs function source_paths, optional event_iloc param,
    optional --event-iloc shell flag, report-kwargs shape) is encoded
    as pre-computed sub-strings consumed by the template. No
    per-renderer branching.
    """
    output_ext = _output_ext_for(ctx.static_backend, spec.renderer_module)
    # NB: use plain string replacement (not .format) so Snakemake's
    # {wildcard} braces in the output_path_template survive unescaped.
    output_path = spec.output_path_template.replace("__OUTPUT_EXT__", output_ext)

    # input: block — `{label} = "<flag>",` for each non-empty input_flag.
    # Label is "consolidated" for multi-sim and sensitivity-member plot
    # rules, "master" for sensitivity-master rules. Empty / missing flags emit
    # `input: []` (regen-only bundle Snakefile: plot files exist on disk via
    # the bundle, rules need no upstream status-flag inputs).
    nonempty_flags = tuple(f for f in spec.input_flags if f)
    additional = tuple(p for p in spec.additional_inputs if p)
    if nonempty_flags or additional:
        # Snakemake parses input: as a Python argument list — positional
        # entries must precede keyword entries.
        positional_lines = [f'"{p}",' for p in additional]
        labeled_lines = [f'{spec.input_label} = "{f}",' for f in nonempty_flags]
        input_block = "input:\n        " + "\n        ".join(positional_lines + labeled_lines)
    else:
        input_block = "input: []"

    # output: report(...) wrapper. report_kwargs carries caption,
    # category, optional subcategory, and labels as pre-formatted dict.
    # report_kwargs is None for static-plot / non-report rules: emit a bare
    # output path with no report() wrapper. The dict branch below is
    # byte-identical to the prior unconditional form, so existing report-rule
    # callers are unchanged.
    if spec.report_kwargs is None:
        output_block = f'"{output_path}"'
    else:
        rk = spec.report_kwargs
        labels_str = rk.get("labels", '{"figure": "?"}')
        # Mirrors the `__OUTPUT_EXT__` substitution at the output path above. The sentinel is
        # the WHOLE label fragment, not just its value, so an unresolvable arm removes the key
        # rather than emitting `"models": ""` -- which `_plot_id_facets` refuses. A rule whose
        # labels carry no sentinel is byte-unchanged, because str.replace is identity there.
        labels_str = labels_str.replace(
            "__MODEL_ARM_LABEL__",
            f', "models": "{ctx.model_arm}"' if ctx.model_arm else "",
        )
        subcategory_line = f'\n            subcategory="{rk["subcategory"]}",' if "subcategory" in rk else ""
        output_block = (
            f"report(\n"
            f'            "{output_path}",\n'
            f'            caption="{rk.get("caption", "")}",\n'
            f'            category="{rk.get("category", "")}",'
            f"{subcategory_line}\n"
            f"            labels={labels_str},\n"
            f"        )"
        )

    # params: block. A rule that reads its Sources block from the figure's manifest passes a
    # callable of the rule's output: Snakemake evaluates it when it builds the report, after
    # the output and its manifest exist. Other rules (the static and combined generators)
    # carry a literal list.
    if spec.sources_from_manifest:
        params_lines = [
            "        source_paths_rst = lambda w, output: "
            '__import__("hhemt.workflow", fromlist=["_sources_rst_from_manifest"])'
            "._sources_rst_from_manifest(output[0]),",
        ]
    else:
        sp = list(spec.source_paths)
        # Snakemake reads a plain string in a ``params:`` value, including each entry
        # of a plain list, as a wildcard reference (a string held inside a dict is
        # not read, but the RST param carries it as text), so a recorded source
        # holding a brace token (the bundle's
        # regeneration Snakefile carries ``{hhemt_home}``-style tokens) raises
        # WildcardError when the DAG is built. A callable is not expanded and
        # delivers the literal text. Deliberately NOT a literal for every spec:
        # the brace-free form is what every self-generated Snakefile carries,
        # and rewriting it would change their bytes for no benefit.
        pending: list = list(sp)
        holds_brace = False
        while pending and not holds_brace:
            item = pending.pop()
            if isinstance(item, str):
                holds_brace = "{" in item or "}" in item
            elif isinstance(item, dict):
                pending.extend(item.values())
            elif isinstance(item, (list, tuple)):
                pending.extend(item)
        source_paths_value = f"{'lambda w: ' if holds_brace else ''}{sp!r}"
        source_paths_rst_value = f"{'lambda w: ' if holds_brace else ''}{format_sources_rst(sp)!r}"
        params_lines = [
            f"        source_paths = {source_paths_value},",
            f"        source_paths_rst = {source_paths_rst_value},",
        ]
    for name, value in spec.extra_params:
        params_lines.append(f"        {name} = {value},")
    params_block = "\n".join(params_lines)

    # shell: block — optional extra CLI flags appear between config_args
    # and --output. Each emitted on its own indented continuation line.
    extra_flags_block = "".join(f"            {flag} \\\n" for flag in spec.extra_cli_flags)

    # Constrain each output wildcard to the enforced charset
    # ^[A-Za-z0-9_.]+$ so the "." within-segment separator of a canonical plot
    # ID can never be mis-inferred as a greedy multi-segment wildcard match if
    # two figures ever share a directory. Derived from spec.wildcards (empty for
    # the singleton no-wildcard rules). Mirrors render_report's
    # `wildcard_constraints: format="zip|html"`.
    if spec.wildcards:
        _wc_lines = "\n".join(f'        {w}="[A-Za-z0-9_.]+",' for w in spec.wildcards)
        wildcard_constraints_block = f"    wildcard_constraints:\n{_wc_lines}\n"
    else:
        wildcard_constraints_block = ""

    # Report-tail plot rules are CPU-only; under `--executor slurm` they must
    # target the CPU processing partition. Without an explicit slurm_partition
    # they inherit `default-resources`' GPU ensemble partition and are
    # rejected/auto-cancelled on GPU-only partitions (the batch_job render
    # failure). Empty report_tail_slurm_partition (consume-side, local mode)
    # emits no partition — byte-identical to the pre-fix form.
    if ctx.report_tail_slurm_partition:
        resources_line = f'slurm_partition="{ctx.report_tail_slurm_partition}", {spec.resources_yaml}'
    else:
        resources_line = spec.resources_yaml

    # Use ctx.python_executable (the full interpreter every other DAG rule
    # uses, e.g. render_report) rather than bare `python`: byte-identical
    # consume-side (ctx.python_executable == "python" there) and deterministic
    # source-side. The rule's conda: directive is inert (use-conda: False).
    return f'''
rule {spec.rule_name}:
    {input_block}
    output:
        {output_block}
{wildcard_constraints_block}    params:
{params_block}
    log: "{spec.log_path_template}"
    conda: "{ctx.conda_env_path}"
    resources: {resources_line}
    shell:
        """
        {ctx.python_executable} -m hhemt.report_renderers._cli {spec.renderer_module} \\
            {ctx.config_args_str} \\
{extra_flags_block}            --output {{output}} \\
            2>&1 | tee {{log}}
        """
'''


def _emit_render_report_rule(
    plot_output_paths: tuple[str, ...],
    ctx: RuleEmissionContext,
    resources_yaml: str,
) -> str:
    """Emit the ``rule render_report`` block.

    ``plot_output_paths`` is the list of (output_ext-resolved) plot
    paths this rule depends on. Each entry is either a literal path or
    a bare `expand("...", ...)` invocation string (for wildcarded
    per-sim/per-member rules); the helper inserts each verbatim into the
    input: block.
    """
    input_lines = "\n        ".join(f"{p}," for p in plot_output_paths)
    return f'''
rule render_report:
    input:
        {input_lines}
    output:
        "analysis_report.{{format}}"
    wildcard_constraints:
        format="zip|html"
    log: "{ctx.log_dir_rel}/render_report_{{format}}.log"
    resources:
{resources_yaml}
    shell:
        """
        {ctx.python_executable} -m hhemt.render_report_runner \\
            {ctx.config_args_str} \\
            --format {{wildcards.format}} \\
            2>&1 | tee {{log}}
        """
'''


@dataclass(frozen=True)
class _RenderTargetPlan:
    """How a generated Snakefile names the report it renders.

    ``formats`` holds the explicit formats when the caller passed
    ``override_report_formats`` or the ``report_html_mode`` setting is ``html`` or ``zip``;
    each format is its own ``analysis_report.{format}`` target. ``formats`` is ``None`` for
    ``report_html_mode="auto"`` with no override: the workflow then declares the single
    format-neutral file ``REPORT_FORMAT_MARKER`` as the render rule's output and the
    ``rule all`` target, because the figure sizes that pick the format do not exist until
    the render rule runs. ``render_report`` writes the chosen format into that file.
    """

    formats: tuple[str, ...] | None

    @property
    def rule_all_targets(self) -> tuple[str, ...]:
        """The quoted ``rule all`` entries for the report."""
        if self.formats is None:
            return (f'"{REPORT_FORMAT_MARKER}"',)
        return tuple(f'"analysis_report.{fmt}"' for fmt in self.formats)

    def rule_head(self, log_dir: str) -> str:
        """The ``output:`` through ``log:`` lines of ``rule render_report``."""
        if self.formats is None:
            return f'''    output:
        "{REPORT_FORMAT_MARKER}"
    log: "{log_dir}/render_report.log"'''
        return f'''    output:
        "analysis_report.{{format}}"
    wildcard_constraints:
        format="zip|html"
    log: "{log_dir}/render_report_{{format}}.log"'''

    @property
    def format_shell_line(self) -> str:
        """The ``--format`` line of the render rule's shell command, empty for the neutral target."""
        return "" if self.formats is None else "            --format {wildcards.format} \\\n"


def _render_target_plan(
    override_report_formats: "list[str] | None",
    report_html_mode: str,
) -> _RenderTargetPlan:
    """The render targets for an explicit override, else for the ``report_html_mode`` setting."""
    if override_report_formats is not None:
        return _RenderTargetPlan(tuple(override_report_formats))
    if report_html_mode == "auto":
        return _RenderTargetPlan(None)
    return _RenderTargetPlan((report_html_mode,))


def _emit_rule_all(
    *,
    status_flags: tuple[str, ...],
    plot_output_paths: tuple[str, ...],
    render_report_targets: tuple[str, ...],
    ctx: RuleEmissionContext,
) -> str:
    """Emit the ``rule all`` block.

    Each tuple's entries are written verbatim into ``input:`` (already
    quote-wrapped or `expand(...)`-wrapped by caller, per the
    source-side emission conventions).
    """
    lines = list(status_flags) + list(plot_output_paths) + list(render_report_targets)
    input_block = "\n        ".join(f"{e}," for e in lines)
    return f"""
rule all:
    input:
        {input_block}
"""


def _per_sim_per_member_rule_all_inputs(
    *,
    member_event_pairs_member,
    disabled: "list[str] | None",
    ext: "dict[str, str]",
    has_swmm_link_outputs: bool = True,
    set_carries_renderer: bool,
) -> list[str]:
    """Return the per-member `rule all` input entries, or [] when not applicable.

    Hoisted from two byte-identical copies in the master and reprocess sensitivity
    generators. The guard lives HERE, not at the call sites: two copies of the
    condition is the duplication this hoist removes, and a per-figure predicate
    added later must land at ONE site or emission and enumeration desync (a
    renderer dropped from emission but left enumerated yields
    MissingInputException; the inverse yields an orphan rule).

    BYTE-NEUTRAL BY CONTRACT: the returned strings, and their order, are exactly
    what the two inlined copies appended. `_emit_rule_all` joins its inputs with a
    fixed separator, so an unchanged list yields an unchanged `rule all` block.
    tests/test_synth_reporting_sets_byte_identity.py is the guard on that claim.
    """
    # Function-local, matching the two call sites this helper replaces: workflow.py
    # imports renderer_active inside methods rather than at module scope, and hoisting
    # to module level here would be the one behavioural change a byte-neutral commit
    # must not make.
    from hhemt.report_renderers._reporting_sets import renderer_active

    if not (set_carries_renderer and member_event_pairs_member and renderer_active("per_sim_per_member", disabled)):
        return []
    _e_pfd = ext["per_sim_per_member_peak_flood_depth"]
    _e_cf = ext["per_sim_per_member_conduit_flow"]
    # The per-member input stems derive from the single-source helper
    # so a future stem-grammar change cannot desync them from the outputs.
    _pfd_member = _plot_output_template(
        renderer_kind="peak_flood_depth",
        subdir="plots/sensitivity/per_sim/member-{member_id}/{event_id}",
        member_id="{member_id}",
        event_id="{event_id}",
    ).replace("__OUTPUT_EXT__", _e_pfd)
    _cf_member = _plot_output_template(
        renderer_kind="conduit_flow",
        subdir="plots/sensitivity/per_sim/member-{member_id}/{event_id}",
        member_id="{member_id}",
        event_id="{event_id}",
    ).replace("__OUTPUT_EXT__", _e_cf)
    entries = [
        f'expand("{_pfd_member}", zip=True, member_id=MEMBER_EVENT_PAIRS_MEMBER, event_id=MEMBER_EVENT_PAIRS_EVT)',
    ]
    # The ENUMERATION half of the TRITON-only conduit-flow gate. Its EMISSION
    # counterpart gates _emit_plot_rule(conduit_emit)
    # on the identical expression; both derive from _get_enabled_model_types(), so they
    # cannot disagree. Enumerating a figure emission drops yields MissingInputException;
    # emitting one enumeration drops yields an orphan rule.
    if has_swmm_link_outputs:
        entries.append(
            f'expand("{_cf_member}", zip=True, member_id=MEMBER_EVENT_PAIRS_MEMBER, event_id=MEMBER_EVENT_PAIRS_EVT)'
        )
    return entries


def _brand_theme_css_map(theme) -> "dict[str, str]":
    """Map a resolved brand_theme model -> report.css.j2 placeholder names."""
    return {
        "uva_blue": theme.primary_color,
        "uva_orange": theme.accent_color,
        "uva_light_gray": theme.neutral_light,
        "uva_medium_gray": theme.neutral_medium,
        "uva_text_gray": theme.text_muted,
        "uva_link_blue": theme.link_color,
    }


_SNAKEFILE_RUNNER_RE = re.compile(r"-m\s+([A-Za-z_][A-Za-z0-9_]*)\.\w+(?:_runner|_workflow)\b")

# Retired member-vocabulary dialects a pre-rename Snakefile bakes. Each form carries a
# delimiter on at least one side so none can match an unrelated word. Measured against
# tests/fixtures/golden_snakefiles/sensitivity_master.Snakefile.golden, a real generated
# artifact: _sa- 38, --sa-id 18, /subanalyses/ 16, __sa. 6.
_SNAKEFILE_RETIRED_VOCAB_RE = re.compile(r"_sa-|__sa\.|/subanalyses/|--sa-id")


def _assert_snakefile_package_current(snakefile_path: Path) -> None:
    """Fail fast at the login node if an on-disk Snakefile bakes a runner module
    path for a distribution other than the installed package, or bakes the retired
    member vocabulary.

    A Snakefile written by a prior ``run()`` before a package rename (e.g.
    ``TRITON_SWMM_toolkit`` -> ``hhemt``) keeps the old ``-m {dist}.{runner}``
    token; re-running ``snakemake --report`` (or any read-existing-Snakefile path)
    against it would surface an hours-deep mid-SLURM ``ModuleNotFoundError``. This
    converts that into a sub-second ``ConfigurationError`` (CLI exit 2). No-ops on
    a current or absent Snakefile.

    The second class is the sub-analysis -> member rename of the plot paths. Only ``render_report(reprocess=True)``
    reads an existing Snakefile without regenerating it -- the execution path calls
    ``write_reprocess_snakefile``, which overwrites -- so a stale file reaches
    ``snakemake --report`` still enumerating ``report()`` targets at pre-rename figure
    paths that ``V0019`` has moved, and the report engine raises "marked for report but
    does not exist". Same remedy, same exit code, one read of the file.
    """
    if not snakefile_path.exists():
        return
    text = snakefile_path.read_text()
    baked = {m.group(1) for m in _SNAKEFILE_RUNNER_RE.finditer(text)}
    current = __name__.split(".", 1)[0]  # "hhemt"
    stale = baked - {current}
    if stale:
        from hhemt.exceptions import ConfigurationError

        raise ConfigurationError(
            field="Snakefile",
            config_path=snakefile_path,
            message=(
                f"On-disk Snakefile bakes runner module path(s) for {sorted(stale)}, "
                f"but the installed package is '{current}'. Regenerate it by re-running "
                f"analysis.run()/submit_workflow() before invoking render/reprocess."
            ),
        )

    retired = sorted({m.group(0) for m in _SNAKEFILE_RETIRED_VOCAB_RE.finditer(text)})
    if retired:
        from hhemt.exceptions import ConfigurationError

        raise ConfigurationError(
            field="Snakefile",
            config_path=snakefile_path,
            message=(
                f"On-disk Snakefile bakes retired member-vocabulary token(s) {retired}. "
                f"Its report() targets name pre-rename figure paths that V0019 has moved, "
                f"so snakemake --report would fail with 'marked for report but does not "
                f"exist'. Regenerate it by re-running "
                f"analysis.run()/submit_workflow() before invoking render/reprocess."
            ),
        )


def _emit_report_artifacts(
    dest_root: Path,
    brand_theme: "Mapping[str, str] | None" = None,
) -> None:
    """Copy report_templates/ -> {dest_root}/report/.

    Uses importlib.resources for package-resource resolution (robust across
    editable and site-packages installs). Falls back to Path(__file__) arithmetic
    only when importlib.resources is unavailable. Requires report_templates/
    to ship as package data under src/hhemt/ via pyproject.toml's
    [tool.setuptools.package-data] entry.

    ``brand_theme`` is a mapping of report.css.j2 placeholder name (uva_blue,
    uva_orange, uva_light_gray, uva_medium_gray, uva_text_gray, uva_link_blue)
    -> hex string. When ``None``, the code-frozen UVA default reproduces the
    pre-branding output byte-for-byte. report.css.j2 is rendered with
    ``string.Template.safe_substitute`` (NOT jinja2) so CSS rule braces and the
    inline data-URI SVG masks pass through untouched.

    The Jinja2 workflow_description.rst.j2 template is renamed to
    workflow_description.rst on copy because Snakemake's report engine
    renders all .rst files through Jinja2 — the .j2 extension is a
    repo-side convention, not a Snakemake one.

    It is a module-level function rather than a builder method so the
    bundle-side consume path (Bundle.regenerate_report) can call it without
    an analysis instance.
    """
    try:
        from importlib.resources import files as _resource_files

        src_templates = Path(str(_resource_files("hhemt") / "report_templates"))
    except (ImportError, ModuleNotFoundError):
        src_templates = Path(__file__).parent / "report_templates"

    dst_report = dest_root / "report"
    dst_report.mkdir(parents=True, exist_ok=True)
    from string import Template as _StrTemplate

    if brand_theme is None:
        brand_theme = {
            "uva_blue": "#232D4B",
            "uva_orange": "#E57200",
            "uva_light_gray": "#F1F1EF",
            "uva_medium_gray": "#DADADA",
            "uva_text_gray": "#666666",
            "uva_link_blue": "#495E9D",
        }
    _css_src = (src_templates / "report.css.j2").read_text()
    _css_rendered = _StrTemplate(_css_src).safe_substitute(brand_theme)
    (dst_report / "report.css").write_text(_css_rendered)
    captions_dst = dst_report / "captions"
    captions_dst.mkdir(exist_ok=True)
    for cap in (src_templates / "captions").glob("*.rst"):
        (captions_dst / cap.name).write_text(cap.read_text())
    (dst_report / "workflow_description.rst").write_text((src_templates / "workflow_description.rst.j2").read_text())


def _sanitize_rule_name(token: str) -> str:
    """Coerce a sentinel rule_token into a valid Snakemake/Python identifier.

    Snakemake rule names must be valid Python identifiers (no ``-``, ``.``).
    Sentinel rule_tokens written by :mod:`run_simulation_runner` follow the
    pattern ``run_{model_type}_evt-{event_id}`` (multisim) or
    ``simulation_{key}_member_{member_id}_evt-{event_id}`` (sensitivity); both contain
    literal hyphens that must be replaced for use as a Snakemake rule name.
    """
    return token.replace("-", "_").replace(".", "_")


def _is_drainage_only(key: str) -> bool:
    """Whether ``key``'s adapter runs no 2D surface solve: the standalone drainage model (DR-12).

    The generator used to compare the key with ``"swmm"`` at two sites (the CPU-only resource
    block and the priority ladder). What it means is that the adapter reads no surface products,
    which its descriptor declares, so a new drainage-only adapter inherits both answers.
    """
    from hhemt.adapters import ScenarioInput, registry

    return not registry.descriptor(key).accepts_input(ScenarioInput.SURFACE_PRODUCTS)


#: Memory floor (MB) of a HEC-RAS simulation job: Wine preprocessing of a mesh needs 11-16 GB, and 1-thread members
#: were OOM-killed at 8000 MB.
HECRAS_MIN_SIM_MEM_MB = 32000


def _hecras_solve_threads(cfg_analysis, key: str) -> int | None:
    """The explicit ``hecras_threads`` when ``key`` is a HEC-RAS adapter, else ``None``.

    A HEC-RAS solve is one serial task whose CPU request is the solver's thread count, so a set value replaces the
    run mode's task-by-thread request; unset leaves the rule exactly as the run mode makes it.
    """
    value = getattr(cfg_analysis, "hecras_threads", None)
    if value is None:
        return None
    from hhemt.adapters._hecras_family import HecrasAdapter

    return int(value) if isinstance(registry.get(key), HecrasAdapter) else None


def _process_which_for(key: str) -> str:
    """The process runner's ``--which`` scope for one adapter key, read from its descriptor (DR-12).

    The three values are the runner's vocabulary: a coupled adapter consolidates both sets, an
    adapter that reads the surface products the TRITON set, and any other the SWMM set. The
    generator used to spell the three keys in a dict and in an if/elif chain; both now ask here.
    """
    from hhemt.adapters import ScenarioInput, registry

    declared = registry.descriptor(key)
    if declared.is_coupled:
        return "both"
    if declared.accepts_input(ScenarioInput.SURFACE_PRODUCTS):
        return "TRITON"
    return "SWMM"


# Pinned to the format emitted by snakemake-executor-plugin-slurm/submit_string.py:29
# (--comment rule_{job.name}_wildcards_{...}). Bump on plugin version changes.
_COMMENT_RULE_PREFIXES: tuple[str, ...] = ("rule_run_", "rule_simulation_")


# SLURM-liveness primitives (_slurm_job_is_live, _SACCT_DEAD_STATES,
# _sacct_states_batched) now live in the leaf module slurm_liveness.py and are
# re-exported at the top of this file (see the import near the module header),
# so every reference below resolves unchanged. They were extracted so the
# lightweight wait_for_sentinel_runner.py subprocess can import them without
# importing this Snakemake-builder surface.


#: Where the toolkit-build stamp lives, relative to the directory of the generated
#: Snakefile that declares it as an input (every generated Snakefile is written into the
#: analysis directory, which is also the working directory of every launch). The name
#: deliberately does not end ``.flag`` or ``.flag.json`` so no flag sweep and no
#: ``workflow_performance`` glob over ``_status/`` ever reads it as a rule's completion record.
_TOOLKIT_BUILD_STAMP_REL = "_status/toolkit_build.stamp"


def _write_toolkit_build_stamp(snakefile_dir: Path) -> Path:
    """Compare-and-write the toolkit-build stamp beside a generated Snakefile.

    The stamp is the compact JSON of ``hhemt.provenance.producing_stamp()``, so its
    CONTENT changes exactly when the running toolkit build (sha, version or dirty flag)
    changes. Rules that declare the stamp as an input are re-fired by Snakemake on that
    content change and on nothing else. The file is rewritten only when the bytes differ,
    so a resume of an unchanged build leaves its bytes and ``st_mtime_ns`` untouched and
    schedules nothing new -- a plain unconditional write would bump the mtime on every
    submit and re-fire the read-model rule on every resume.

    ``producing_stamp`` is imported at call time, not at module import, because
    ``hhemt.provenance`` pulls in the RO-Crate machinery that this module must not load
    at import.
    """
    import json
    import os
    import tempfile

    from hhemt.provenance import producing_stamp

    stamp_path = Path(snakefile_dir) / _TOOLKIT_BUILD_STAMP_REL
    text = json.dumps(producing_stamp(), sort_keys=True, separators=(",", ":"))
    try:
        if stamp_path.read_text() == text:
            return stamp_path
    except OSError:
        pass  # absent or unreadable: fall through to the write
    stamp_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(stamp_path.parent), prefix=stamp_path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        # EXEMPT-DU: status-flag
        os.replace(tmp_name, stamp_path)
    except BaseException:
        # EXEMPT-DU: transient-intermediate
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return stamp_path


def _write_snakefile_atomic(path: Path, content: str) -> Path:
    """Write a generated Snakefile atomically, preserving the displaced one.

    Two properties, each answering a measured 2026-08-31 failure, and NEITHER
    depending on an orchestrator-liveness verdict.

    ATOMIC -- temp + ``os.replace``, so a concurrent reader (another driver's
    DAG construction, a ``snakemake --report``, an operator) never observes a
    half-written Snakefile. The same idiom
    ``orchestrator_sentinels.write_orchestrator_sentinel`` and
    ``status_flags.write_status_flag`` already use, for the same stated reason.

    ARCHIVING -- the displaced file is renamed to ``{name}.prev`` first, so the
    previous generation survives exactly one overwrite. On 2026-08-31 a second
    driver overwrote a live driver's Snakefile with an 11,394-wait-rule variant.
    The running process had already parsed its own copy and was unaffected, but
    the artifact the tree's NEXT reader parses no longer matched the running
    DAG, and reconstructing what had been displaced cost a diagnosis turn.
    ``diff Snakefile Snakefile.prev`` answers it. One deep, deliberately: an
    N-deep rotation accumulates in a DU-counted tree and would need a retention
    policy, while ``.prev`` answers the question that was actually asked.

    NOT gated on the liveness verdict, and the redundancy argument is recorded
    so it is not re-added. A REFUSED submit never reaches a write, and a
    PERMITTED-or-OVERRIDDEN submit carries a verdict a second gate would honour
    identically -- so a verdict-gated write changes no outcome in either branch,
    while leaving the actual harm (an artifact that disagrees with the running
    DAG) intact in every case it permits.

    Used by EVERY generated-Snakefile writer in the toolkit -- the production
    ``Snakefile`` (three multisim + three sensitivity-master branches), the
    ``Snakefile.reprocess`` pair, the three ``Snakefile.delete`` /
    ``Snakefile.reprocess_delete`` writers, and ``Snakefile.static``. The
    reprocess pair matters most after the production file:
    ``render_report(reprocess=True)`` runs ``snakemake --report`` against
    ``Snakefile.reprocess``, so a clobber there reaches a RENDERED REPORT rather
    than only an operator's diagnosis.

    BUILD STAMP -- when ``content`` declares ``_TOOLKIT_BUILD_STAMP_REL`` as an input, the
    stamp is compare-and-written (``_write_toolkit_build_stamp``) BEFORE the Snakefile, so
    every launch of a Snakefile that declares it is preceded by the write that makes it
    resolvable, on the guarded and unguarded launch paths alike and on a dry run's
    ``Snakefile.dryrun`` too. The condition is the need itself -- the delete and static
    Snakefiles do not declare the stamp and so write none -- which is why no list of call
    sites is kept. Stamp first rather than last: a failure between the two writes then
    leaves a stamp no Snakefile has consumed (one spurious re-fire), where the opposite
    order would leave a Snakefile whose declared input does not exist.
    """
    import os
    import tempfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if _TOOLKIT_BUILD_STAMP_REL in content:
        _write_toolkit_build_stamp(path.parent)
    if path.exists():
        try:
            path.replace(path.with_name(path.name + ".prev"))
        except OSError:
            pass  # archiving is best-effort and must never block a submit
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(content)
        os.replace(tmp_name, path)
    except BaseException:
        # EXEMPT-DU: transient-intermediate
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return path


def _resolve_snakefile_path(analysis_dir: Path, *, dry_run: bool) -> Path:
    """Resolve the production-Snakefile destination for one submit.

    THE INVARIANT: **a dry run never DISPLACES a Snakefile; it may CREATE one.**

    Why displacement is the harm and not merely the overwrite. The production
    Snakefile's content is NOT invariant -- ``generate_snakefile_content`` takes
    ``alive_by_token`` from a live ``_reconcile_inflight_submissions``, so the
    same call executed while an arm is in flight generates the WAIT-RULE form.
    Measured 2026-08-31: 11,394 wait rules in place of three wildcarded run
    rules. A bare ``--dry-run`` against a live arm therefore installs that form
    over the good one with NO second driver and NO override involved, and the
    ``.prev`` archive recovers it only if someone thinks to look -- which an
    operator running a diagnostic is the least likely person to do. Routing the
    rehearsal to ``Snakefile.dryrun`` removes the question instead of answering
    it, and costs no parameter threading: every dry-run branch already returns
    before submission, so the local variable is the only consumer.

    Why the ``exists()`` condition, which is a rule and not a special case.
    Displacement is only possible where there is something to displace. On a
    fresh tree the legacy behaviour is strictly BETTER than a redirect: it
    leaves the operator, ``Analysis.df_status``, ``df_snakemake_allocations``
    (both parse ``analysis_dir/"Snakefile"`` by literal name) and
    ``tests/test_workflow_1job_dry_run.py``'s explicit "Snakefile should be
    generated even in dry-run" assertion with a file to read. So the redirect
    fires only when the production file already exists.

    Scoped to the production ``Snakefile`` deliberately. The reprocess, delete
    and static generators consume no reconcile state and emit no wait rules, so
    their content IS stable across a dry run and the ``.prev`` archive in
    ``_write_snakefile_atomic`` is sufficient for them. Widening this redirect
    to those writers would require threading ``dry_run`` into
    ``write_reprocess_snakefile`` and friends to buy nothing.
    """
    production = Path(analysis_dir) / "Snakefile"
    if dry_run and production.exists():
        return production.with_name("Snakefile.dryrun")
    return production


def _raise_if_dry_run_failed(dry_run_result: dict, *, phase: str) -> None:
    """Raise ``WorkflowPlanningError`` when a pre-submit dry run reported failure.

    ONE site for the check every submit arm performs before it submits or returns its
    ``dry_run_result``. A failed plan is a planning failure with a documented class and
    exit code (``EXIT_CODE_MAP[WorkflowPlanningError]``, 3), not a bare ``RuntimeError``
    that the CLI reports as ``Unexpected Error`` (10). ``phase`` names the calling arm
    (``single_job``, ``batch_job``, ``local``, ``slurm``, or their ``sensitivity_``
    forms) and is exposed as ``exc.phase``; the composed message keeps the historical
    ``Dry run failed; workflow submission aborted.`` text as its reason.
    """
    if dry_run_result.get("success"):
        return
    raise WorkflowPlanningError(
        phase=phase,
        reason=(
            "Dry run failed; workflow submission aborted.\n"
            f"  reason: {dry_run_result.get('message', '<no message returned>')}\n"
            f"  snakemake log: {dry_run_result.get('snakemake_logfile', '<none>')}\n"
            "  (the log may be node-local and absent if this ran in a batch job)"
        ),
    )


def _max_plausible_job_lifetime_min(cfg_analysis, *, slack_min: int = 30) -> int:
    """Upper bound on how long a sim job could plausibly run: its own SLURM
    walltime + slack (queue/startup/accounting lag). The bound for the two
    mtime-age fail-safes on unanswerable liveness: the UNKNOWN bucket of
    ``_classify_stale_via_sacct`` and ``_orchestrator_liveness_gate``. It is NOT the
    wait-rule poll cap or the ``_queued/`` age-out, which read
    hpc_max_wait_for_inflight_min directly, because a queued job's age is queue
    time, which routinely exceeds run time. Falls back to
    hpc_max_wait_for_inflight_min only when hpc_total_job_duration_min is unset
    (e.g. local mode)."""
    base = cfg_analysis.hpc_total_job_duration_min
    if base is None:
        return cfg_analysis.hpc_max_wait_for_inflight_min
    return base + slack_min


def _corroborate_not_live(job_id: str) -> str:
    """Second query for a "not live" squeue verdict — the D1 corroboration.

    ``squeue -j`` reporting no live state is NOT evidence that the job is gone:
    it is equally what a job whose accounting record has aged out looks like,
    and what a slow or absent ``squeue`` binary looks like. A caller that
    reclaims a sentinel, or admits a delete, on the squeue answer alone can
    therefore discard the record of a job that is still in the scheduler — so
    every such caller asks this corroborator first.

    One batched ``sacct`` row, ~15 ms. Three answers, and the caller chooses its
    own behaviour for each: the sites that consume this disagree about
    ``"unknown"`` on purpose and must not be uniformised here.

    - ``"dead"``    — sacct returned a row in a terminal state
      (:data:`_SACCT_DEAD_STATES`). The job is gone.
    - ``"alive"``   — sacct returned a NON-terminal row. Still in the
      scheduler; never reclaim on this.
    - ``"unknown"`` — sacct returned no row, or could not answer at all.
      Deliberately NOT-KNOWN rather than not-running: ``_sacct_states_batched``
      returns an empty map and never raises on a timeout, a non-zero exit and
      an absent binary, so "could not ask" and "asked and got nothing" collapse
      into this single state. Both fail toward a hold, never a reclaim — and a
      caller that wants a bounded hold supplies its own age tier.

    Deliberately NOT :func:`hhemt.slurm_liveness.job_is_dead_confirmed`: that
    helper re-probes squeue itself and collapses alive and unknown into one
    ``False``, which is exactly the distinction the callers above need.
    """
    row = _sacct_states_batched([job_id]).get(job_id)
    if row is None:
        return "unknown"
    return "dead" if row[0] in _SACCT_DEAD_STATES else "alive"


# Tmux orchestrator-log parse. Snakemake prints one `rule {name}:` block per
# selected job (4-space `input:/output:/log:/jobid:/reason:/wildcards:/…` lines — `jobid:`
# precedes `wildcards:`) and, once sbatch returns, `Job {n} has been submitted with SLURM jobid
# {m} (log: …)`. The token is read from the block's FLAG PATH (`output:`, or the `reason:` line
# that repeats it), which carries the REAL event id in both generators; the master's rule NAME is
# sanitized (`.`/`-` -> `_`, inline in generate_master_snakefile_content) and the multisim
# `wildcards:` line arrives after
# `jobid:`, so neither is used.
_TMUX_SUBMIT_RE = re.compile(r"^Job (\d+) has been submitted with SLURM jobid (\d+)")
_TMUX_RULE_RE = re.compile(r"^rule (\S+):\s*$")
_TMUX_JOBID_RE = re.compile(r"^\s+jobid:\s*(\d+)\s*$")
_TMUX_MULTISIM_FLAG_RE = re.compile(r"_status/c_run_(?P<m>[a-z]+)_evt-(?P<e>[^\s\"',]+?)_complete\.flag")
_TMUX_MEMBER_FLAG_RE = re.compile(
    r"_status/c_run_(?P<m>[a-z]+)_member-(?P<mid>[^\s\"',]+?)_evt-(?P<e>[^\s\"',]+?)_complete\.flag"
)


def parse_tmux_submissions(text: str) -> dict[str, str]:
    """Recover ``{rule_token: slurm_jobid}`` for every SIM rule the executor SUBMITTED, from a
    tmux orchestrator log. Pure: text in, dict out.

    Tokens follow ``run_simulation_runner``'s ``_rule_token``: ``run_{model}_evt-{event_id}``
    (multisim, rule ``run_{model}``) and ``simulation_{key}_member_{mid}_evt-{event_id}`` (sensitivity
    master, rule ``simulation_{key}_member_{mid}_evt_{sanitized}``), both derived from the c_run FLAG
    PATH inside the block. A retried job re-prints its block, so the NEWEST submission of a token
    wins. Every column-0 line that is not ``rule X:`` closes the current block, so a ``jobid:``
    under ``Error in rule …:`` or ``Group job …`` is never attributed to a stale rule. Non-sim
    rules (prepare/process/consolidate/wait_for_*/plots) are ignored by rule-name prefix.
    """
    by_snakemake_id: dict[str, dict] = {}
    block: dict | None = None
    tokens: dict[str, str] = {}
    for line in text.splitlines():
        if line and not line[0].isspace():
            m = _TMUX_RULE_RE.match(line)
            block = {"rule": m.group(1), "token": None} if m else None
            m = _TMUX_SUBMIT_RE.match(line)
            if m:
                blk = by_snakemake_id.get(m.group(1))
                if blk and blk["token"]:
                    tokens[blk["token"]] = m.group(2)
            continue
        if block is None:
            continue
        r = block["rule"]
        if block["token"] is None and (r.startswith("run_") or r.startswith("simulation_")):
            mm = _TMUX_MEMBER_FLAG_RE.search(line)
            if mm and r.startswith("simulation_"):
                block["token"] = f"simulation_{mm.group('m')}_member_{mm.group('mid')}_evt-{mm.group('e')}"
            elif not mm:
                ms = _TMUX_MULTISIM_FLAG_RE.search(line)
                if ms and r.startswith("run_"):
                    block["token"] = f"run_{ms.group('m')}_evt-{ms.group('e')}"
        m = _TMUX_JOBID_RE.match(line)
        if m:
            by_snakemake_id[m.group(1)] = block
    return tokens


# ---- Snakemake log outcomes: which errored jobs never finished ----------------------------
#
# Snakemake writes an ``Error in rule R:`` block for EVERY failed attempt, including the
# attempts it then restarts, so a scan that counts those headers reports a rule Snakemake
# retried to success as permanently failed. The job's identity is the ``jobid:`` integer
# printed inside the block: a restarted attempt is the same Job object re-queued under the
# same integer, and a success prints ``Finished jobid: N (Rule: R)``. An error block is a
# single log record (header, an optional ``message:`` line, then ``jobid:``), so its own jobid
# is the first ``jobid:`` line after the header. It is read FORWARD and never backward,
# because the job's START block, which precedes the error header, also carries a ``jobid:``
# line, and with concurrent jobs the nearest preceding one can belong to a different job.
_SNAKEMAKE_ERROR_HEADER_RE = re.compile(r"^Error in rule (\w+):")
_SNAKEMAKE_BLOCK_JOBID_RE = re.compile(r"^\s+jobid:\s*(\d+)\s*$")
_SNAKEMAKE_FINISHED_RE = re.compile(r"^Finished jobid: (\d+) \(Rule: (\w+)\)")


def parse_snakemake_job_outcomes(text: str) -> tuple[list[dict], list[dict]]:
    """Split a Snakemake log's errored jobs into never-finished failures and retried successes.

    Returns ``(failed, retried_to_success)``. ``failed`` holds one
    ``{rule_token, jobid, reason}`` record per ``(jobid, rule)`` pair that has an error block
    and no later ``Finished jobid: N (Rule: R)`` line. A header whose block carries no
    parseable ``jobid:`` line still yields a record, with ``jobid: None``: an error we cannot
    attribute is kept rather than dropped. ``retried_to_success`` holds one
    ``{rule, jobid, attempts}`` record per pair that errored and later finished, where
    ``attempts`` is the pair's error-block count plus one (the finishing attempt).

    The forward read for a block's jobid stops at the next blank line, the next
    ``Error in rule`` header or the next ``Finished jobid`` line, so it never borrows the
    jobid of a later record. Not established: this reads the layout of Snakemake 9.15.0's
    plain-text log; a different log format yields headers with ``jobid: None``, which fail
    closed.
    """
    lines = text.splitlines()
    error_counts: dict[tuple[int | None, str], int] = {}
    last_error_at: dict[tuple[int | None, str], int] = {}
    # Line index of each pair's LAST finish: only a finish after the pair's last error block
    # clears it, so an earlier run's success (an appended log) cannot hide a later failure.
    finished_at: dict[tuple[int, str], int] = {}
    for i, line in enumerate(lines):
        fin = _SNAKEMAKE_FINISHED_RE.match(line)
        if fin:
            finished_at[(int(fin.group(1)), fin.group(2))] = i
            continue
        hdr = _SNAKEMAKE_ERROR_HEADER_RE.match(line)
        if not hdr:
            continue
        jobid: int | None = None
        for follow in lines[i + 1 :]:
            if not follow.strip() or _SNAKEMAKE_ERROR_HEADER_RE.match(follow) or _SNAKEMAKE_FINISHED_RE.match(follow):
                break
            jid = _SNAKEMAKE_BLOCK_JOBID_RE.match(follow)
            if jid:
                jobid = int(jid.group(1))
                break
        key = (jobid, hdr.group(1))
        error_counts[key] = error_counts.get(key, 0) + 1
        last_error_at[key] = i
    failed: list[dict] = []
    retried: list[dict] = []
    for (jobid, rule), n_errors in error_counts.items():
        if jobid is not None and finished_at.get((jobid, rule), -1) > last_error_at[(jobid, rule)]:
            retried.append({"rule": rule, "jobid": jobid, "attempts": n_errors + 1})
        else:
            failed.append({"rule_token": rule, "jobid": jobid, "reason": "snakemake-log failure (no _failed marker)"})
    return failed, retried


# ---- the local failure message: which rules the Snakemake log says failed ---------------------
#
# A local Snakemake failure used to return only the analysis directory, so a reader had to find
# and open the master log to learn which rule failed. The message now carries the return code,
# the log FILE path and each ``Error in rule R:`` block of that log, capped and in log order.
# Retried-to-success blocks are shown too, after the never-finished ones: a block Snakemake retried
# to success is still a record of what went wrong on the way, and the cap, not a filter, bounds
# the message. A block runs from its header to the next blank line, the next
# header or the next ``Finished jobid`` line, the same boundary the job-outcome parser reads.
LOCAL_FAILURE_MAX_ERROR_BLOCKS = 10
LOCAL_FAILURE_MAX_BLOCK_LINES = 25


def extract_snakemake_error_blocks(
    text: str,
    *,
    max_blocks: int = LOCAL_FAILURE_MAX_ERROR_BLOCKS,
    max_block_lines: int = LOCAL_FAILURE_MAX_BLOCK_LINES,
) -> tuple[list[str], int]:
    """Return the first ``max_blocks`` ``Error in rule`` blocks of a Snakemake log and the total count.

    Each returned block is the header line and the lines that follow it up to the block's end, cut to
    ``max_block_lines`` lines with a marker naming how many lines were dropped. The count is over every
    block in the log, so a caller can say how many were not shown. Not established: this reads the
    layout of Snakemake 9.15.0's plain-text log, where a block ends at a blank line.
    """
    lines = text.splitlines()
    blocks: list[str] = []
    total = 0
    for i, line in enumerate(lines):
        if not _SNAKEMAKE_ERROR_HEADER_RE.match(line):
            continue
        total += 1
        if len(blocks) >= max_blocks:
            continue
        body = [line]
        for follow in lines[i + 1 :]:
            if not follow.strip() or _SNAKEMAKE_ERROR_HEADER_RE.match(follow) or _SNAKEMAKE_FINISHED_RE.match(follow):
                break
            body.append(follow)
        if len(body) > max_block_lines:
            dropped = len(body) - max_block_lines
            body = body[:max_block_lines] + [f"    ... ({dropped} more line(s) of this block in the log)"]
        blocks.append("\n".join(body))
    return blocks, total


def local_snakemake_run_result(
    returncode: int, snakemake_logfile: Path, snakefile_path: Path, *, verbose: bool
) -> dict:
    """The dict a finished local Snakemake run returns: success on exit 0, else the failure message with rule blocks."""
    if returncode != 0:
        error_msg = format_local_snakemake_failure_message(returncode, snakemake_logfile, snakefile_path)
        if verbose:
            print(f"[Snakemake] ERROR: {error_msg}", flush=True)
        return {
            "success": False,
            "mode": "local",
            "snakefile_path": snakefile_path,
            "job_id": None,
            "message": error_msg,
            "snakemake_logfile": snakemake_logfile,
        }

    if verbose:
        print("[Snakemake] Workflow completed successfully", flush=True)

    return {
        "success": True,
        "mode": "local",
        "snakefile_path": snakefile_path,
        "job_id": None,
        "message": "Workflow completed successfully",
        "snakemake_logfile": snakemake_logfile,
    }


def format_local_snakemake_failure_message(returncode: int, snakemake_logfile: Path, snakefile_path: Path) -> str:
    """Compose the message a failed local Snakemake run returns: return code, log file, failing rule blocks."""
    parts = [
        f"Snakemake workflow failed (return code {returncode}).",
        f"Snakemake log: {snakemake_logfile}",
        f"See logs for {snakefile_path.parent}",
    ]
    try:
        text = Path(snakemake_logfile).read_text(errors="replace")
    except OSError as exc:
        parts.append(f"The Snakemake log could not be read ({exc}), so no failing rule is named.")
        return "\n".join(parts)
    all_blocks, total = extract_snakemake_error_blocks(text, max_blocks=10**9)
    if total == 0:
        parts.append("No 'Error in rule' block was found in the Snakemake log; read the log for the cause.")
        return "\n".join(parts)
    # Never-finished blocks first, then retried-to-success blocks to fill the cap, each group in log
    # order. Deliberately NOT plain log order: with the default retry budget a rule that retried
    # to success writes up to three blocks, so ten early retried blocks could push the one block
    # that explains the failure out of the cap (measured: 12 retried blocks then one never-finished
    # block showed 10 of 13 and omitted the never-finished rule).
    failed, _retried = parse_snakemake_job_outcomes(text)
    never_finished = {(f["jobid"], f["rule_token"]) for f in failed}
    never_finished_rules_without_jobid = {f["rule_token"] for f in failed if f["jobid"] is None}
    group_never: list[str] = []
    group_retried: list[str] = []
    for block in all_blocks:
        rule = _SNAKEMAKE_ERROR_HEADER_RE.match(block.splitlines()[0]).group(1)  # type: ignore[union-attr]
        jobid = next(
            (int(m.group(1)) for ln in block.splitlines()[1:] if (m := _SNAKEMAKE_BLOCK_JOBID_RE.match(ln))), None
        )
        if (jobid, rule) in never_finished or (jobid is None and rule in never_finished_rules_without_jobid):
            group_never.append(block)
        else:
            group_retried.append(block)
    shown_never = group_never[:LOCAL_FAILURE_MAX_ERROR_BLOCKS]
    shown_retried = group_retried[: LOCAL_FAILURE_MAX_ERROR_BLOCKS - len(shown_never)]
    shown = len(shown_never) + len(shown_retried)
    parts.append(
        f"{shown} of {total} 'Error in rule' block(s) from the log; "
        f"{len(group_never)} never finished, {len(group_retried)} were retried to success."
    )
    if shown_never:
        parts.append(f"Never-finished rule(s), {len(shown_never)} of {len(group_never)} shown, in log order:")
        parts.extend(shown_never)
    if shown_retried:
        parts.append(f"Retried to success, {len(shown_retried)} of {len(group_retried)} shown, in log order:")
        parts.extend(shown_retried)
    if total > shown:
        parts.append(f"... {total - shown} more 'Error in rule' block(s) in {snakemake_logfile}")
    return "\n".join(parts)


# ---- the log files a single-job sbatch script names -------------------------------------
#
# The waited ``1_job_many_srun_tasks`` path has no Snakemake log of its own: Snakemake runs
# inside the allocation and writes to the job's standard streams, which go wherever the
# script's ``#SBATCH`` error and output directives send them. Snakemake logs to STDERR, so
# error-path directives are read before output-path ones. Every directive is read, not only
# the one sbatch applies: the generator writes its own pair and a user's
# ``additional_sbatch_args`` can add more, and reading all of them is correct whichever one
# sbatch honours. The spellings follow getopt_long, which sbatch parses every ``#SBATCH`` line
# with: ``-e P`` / ``-eP``, and the long name under any prefix of two or more characters
# (``error`` is the only sbatch long option beginning ``er`` and ``output`` the only one
# beginning ``ou``), as ``=P`` or `` P``. Not read, and therefore swept as empty text: a path
# set by the ``SBATCH_ERROR`` / ``SBATCH_OUTPUT`` environment variables, a quoted path
# containing whitespace, ``-e`` bundled behind no-argument short flags (``-Qe P``), and a
# path whose name keeps a ``%`` pattern after ``%j`` is substituted (``%x``, ``%A``).
def _sbatch_log_directive_paths(script_text: str) -> tuple[list[str], list[str]]:
    """The error-path and output-path values every ``#SBATCH`` line names, in script order."""
    error_paths: list[str] = []
    output_paths: list[str] = []
    for raw in script_text.splitlines():
        line = raw.strip()
        if not line.startswith("#SBATCH"):
            continue
        tokens = line[len("#SBATCH") :].split()
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            target: list[str] | None = None
            value: str | None = None
            if tok.startswith("--"):
                name, sep, attached = tok[2:].partition("=")
                if len(name) >= 2 and "error".startswith(name):
                    target = error_paths
                elif len(name) >= 2 and "output".startswith(name):
                    target = output_paths
                if target is not None:
                    if sep:
                        value = attached
                    elif i + 1 < len(tokens):
                        value = tokens[i + 1]
                        i += 1
            elif tok[:2] in ("-e", "-o"):
                target = error_paths if tok[:2] == "-e" else output_paths
                if len(tok) > 2:
                    value = tok[2:]
                elif i + 1 < len(tokens):
                    value = tokens[i + 1]
                    i += 1
            if target is not None and value:
                target.append(value)
            i += 1
    return error_paths, output_paths


def assemble_single_job_log_text(script_path: Path | None, job_id: str | None) -> tuple[str, Path | None]:
    """The text of every log file a single-job script names, error paths first.

    Returns ``(text, first_error_path_read)``. Each path has ``%j`` replaced by ``job_id`` and
    is read once; a relative path resolves against the script's directory. A path that still
    contains ``%``, does not exist or cannot be read contributes nothing, so a script that
    names no readable path yields ``("", None)`` and the sweep sees what it saw before this
    reader existed. A fixed-name path (no ``%`` at all) is read whether or not sbatch applied
    it, so a stale file from an earlier run, or a file opened with ``--open-mode=append``, can
    surface that run's failures: a false failure, never a false clean.
    """
    if script_path is None or job_id is None:
        return "", None
    try:
        script_text = Path(script_path).read_text()
    except OSError:
        return "", None
    error_paths, output_paths = _sbatch_log_directive_paths(script_text)
    texts: list[str] = []
    seen: set[Path] = set()
    first_error: Path | None = None
    n_error = len(error_paths)
    for idx, raw_path in enumerate(error_paths + output_paths):
        resolved = raw_path.replace("%j", str(job_id))
        if "%" in resolved:
            continue
        path = Path(resolved)
        if not path.is_absolute():
            path = Path(script_path).parent / path
        if path in seen:
            continue
        seen.add(path)
        try:
            texts.append(path.read_text())
        except OSError:
            continue
        if idx < n_error and first_error is None:
            first_error = path
    return "\n".join(texts), first_error


def _squeue_live_jobids(run_uuids: tuple[str, ...], *, timeout_s: float = 20.0) -> set[str] | None:
    """PENDING/RUNNING/COMPLETING SLURM job ids whose sbatch ``--job-name`` is one of ``run_uuids``
    (the executor names every job after its run UUID). ``None`` when squeue is absent, fails or
    times out — the caller treats None as NOT-KNOWN (mtime tier governs), never as "nothing live".
    ``CG`` is included deliberately: a completing job held by the reconcile yields a wait rule that
    resolves within seconds, and ``scancel`` on a completing job is a no-op — harmless in both
    consumers."""
    if not run_uuids:
        return None
    live: set[str] = set()
    for uuid in run_uuids:
        try:
            out = subprocess.run(
                ["squeue", "--name", uuid, "-h", "-t", "PD,R,CG", "-o", "%i"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except (subprocess.SubprocessError, OSError):  # FileNotFoundError (no squeue) is an OSError
            return None
        if out.returncode != 0:
            return None
        live.update(tok.strip() for tok in out.stdout.split() if tok.strip())
    return live


def _rekey_queued_from_tmux_logs(queued_dir: Path, pending_tokens: list[str], log_dir: Path | None) -> list[str]:
    """Rewrite ``_queued/{token}.json`` with the jobid the executor was OBSERVED to submit,
    and unlink tokens that were planned but never submitted.

    ``_write_queued_sentinels`` writes the FULL planned token set at launch, so under a
    ``--jobs`` cap smaller than the planned set most sentinels name a sim SLURM never saw
    (measured 2026-09-12: 10,884 sentinels, ~10,374 never submitted). Reads every ``tmux_session_*.log``
    under ``log_dir`` oldest->newest (a resumed driver's sims were submitted under an earlier
    log; the newest submission of a token wins). Returns the tokens that SURVIVE. NO-OP —
    returns ``pending_tokens`` unchanged and unlinks nothing — when ``log_dir`` is None/absent
    or holds no tmux log: absence of evidence is not evidence of non-submission. KNOWN
    LIMITATION: that guard is directory-level — if an OLDER tmux log of a resumable
    campaign is pruned while a newer one exists, or the driver is killed inside the
    sbatch-return->print window, a live token's sentinel is dropped and the sim re-runs
    (double submission). Operators must not prune older tmux logs of a resumable campaign;
    this function has no per-log guard.
    """
    if not pending_tokens or log_dir is None or not Path(log_dir).is_dir():
        return list(pending_tokens)
    logs = sorted(Path(log_dir).glob("tmux_session_*.log"), key=lambda p: p.stat().st_mtime)
    if not logs:
        return list(pending_tokens)
    observed: dict[str, str] = {}
    for path in logs:
        try:
            observed.update(parse_tmux_submissions(path.read_text(errors="replace")))
        except OSError:
            continue
    survivors: list[str] = []
    n_rekeyed = n_dropped = 0
    for tok in pending_tokens:
        qpath = queued_dir / f"{tok}.json"
        jid = observed.get(tok)
        if jid is None:
            # EXEMPT-DU: status-dir-cleanup
            qpath.unlink(missing_ok=True)  # planned, never submitted -> re-run
            n_dropped += 1
            continue
        payload = json.dumps({"rule_token": tok, "slurm_jobid": jid}, sort_keys=True)
        try:
            if qpath.read_text() != payload:
                qpath.write_text(payload)  # mtime bump is correct: the sentinel now names a real job
                n_rekeyed += 1
        except OSError:
            pass
        survivors.append(tok)
    if n_rekeyed or n_dropped:
        print(
            f"[reconcile] _queued/ re-key from {len(logs)} tmux log(s): {n_rekeyed} sentinel(s) now carry an "
            f"observed jobid, {n_dropped} planned-never-submitted sentinel(s) unlinked (they re-run).",
            flush=True,
        )
    return survivors


class _ClearedToken(NamedTuple):
    """Self-describing record for a token ``_classify_stale_via_sacct`` reclaimed as
    stale (replaces the positional 4-tuple so the reconcile surface and tests read
    field names)."""

    rule_token: str
    job_id: str
    state: str
    reason: str


class _ReportingSetDispatchMixin:
    """Registry-driven plot-rule dispatcher shared by the multisim and
    sensitivity-master/reprocess generators.

    Replaces the hardcoded `_build_plot_rule_block_*` call lists (duplicated
    across `generate_snakefile_content`, `generate_master_snakefile_content`, and
    `generate_reprocess_master_snakefile_content`) with one dispatcher that
    iterates the active reporting set's `renderer_selection`. `SnakemakeWorkflowBuilder`
    and `SensitivityAnalysisWorkflowBuilder` are composition-related (the
    sensitivity builder holds a `_base_builder`), not inheritance-related, so the
    dispatcher lives in a mixin both inherit: `getattr(self, "_base_builder", self)`
    resolves the five common builders to the base builder when `self` is the
    sensitivity builder and to `self` when `self` is the base builder; the two
    conditional builders (per_sim_per_member, sensitivity_benchmarking) live only on
    the sensitivity builder and resolve via getattr.
    """

    # Predicate-key -> predicate over the per-call predicate_inputs dict. The
    # values (independent_vars, member_event_pairs_member) are METHOD-LOCALs inside the
    # master/reprocess generators (NOT instance attributes), threaded in via
    # predicate_inputs; getattr-on-self would always be None.
    _RENDERER_PREDICATES = {
        "has_independent_vars": lambda inp: bool(inp.get("independent_vars")),
        "has_member_event_pairs": lambda inp: bool(inp.get("member_event_pairs_member")),
        # The compute-sensitivity EDA adapter fires only when the master
        # carries an EDA artifact (the eda calc ran, producing plots/eda/*.zarr).
        # Threaded via predicate_inputs["has_eda_artifact"] at the generator sites.
        "has_eda_artifact": lambda inp: bool(inp.get("has_eda_artifact")),
        # compute_config_byte_identity requires raw outputs to have survived. Config-read (not an on-disk
        # stat) because the predicate must answer at Snakefile-GENERATION time, and
        # an on-disk sweep here is O(configs x events) login-node work. The
        # renderer carries the on-disk check and degrades honestly.
        "has_preserved_raw_outputs": lambda inp: bool(inp.get("has_preserved_raw_outputs")),
        # A SWMM-derived figure (conduit flow) is not applicable to a TRITON-only
        # analysis. Threaded from analysis._get_enabled_model_types() at the generator
        # sites. Consumed PER TEMPLATE (RuleSpecTemplate.predicate_key), not per
        # selection: per_sim_per_member's two templates differ in applicability.
        "has_swmm_link_outputs": lambda inp: bool(inp.get("has_swmm_link_outputs")),
    }

    def _resolve_active_reporting_set(self, analysis):
        """Resolve ``analysis``'s active ReportingSet, the set the plot-rule dispatcher reads.

        `_active_reporting_set` is set only at analysis.run() entry, so a
        generate-without-run() path (e.g. the byte-identity test, which configures
        but never runs the analysis; render_report_runner on a fresh instance)
        must fall back to the CSV-free name resolver — mirroring the established
        getattr-fallback in `analysis.render_report`'s category-order block. The
        fallback resolves to the SAME set the run-entry attr would hold (default
        for multisim, benchmarking for sensitivity), so the emitted Snakefile is byte-identical.
        """
        active = getattr(analysis, "_active_reporting_set", None)
        if active is not None:
            return active
        from hhemt.config.report import resolve_active_reporting_set

        cfg_report = getattr(analysis, "_cfg_report", None)
        if cfg_report is None:
            cfg_report = analysis.cfg_analysis.report
        return resolve_active_reporting_set(
            cfg_report,
            is_sensitivity=analysis.cfg_analysis.toggle_sensitivity_analysis,
        )

    def _resolve_disabled_renderers(self, analysis) -> list[str]:
        """Resolve ``analysis``'s report_config.disabled_renderers.

        Mirrors _resolve_active_reporting_set's cfg-report lookup: prefer the
        run-entry snapshot (`_cfg_report`, set at analysis.run() entry), falling
        back to `cfg_analysis.report` for the generate-without-run() paths (the
        byte-identity test, render_report_runner on a fresh instance). Returns the
        builder_key values the active reporting set must drop at every emission AND
        enumeration site — threaded to _emit_active_set_plot_rules (emission) and
        consumed alongside it at each rule all / render_report site (enumeration).
        """
        cfg_report = getattr(analysis, "_cfg_report", None)
        if cfg_report is None:
            cfg_report = analysis.cfg_analysis.report
        return list(cfg_report.disabled_renderers)

    def _builder_call_kwargs(self, builder_key, input_flag, ctx, inputs):
        """Resolve the exact kwargs for one builder_key (the 8
        `_build_plot_rule_block_*` builders are LEFT UNCHANGED, so their
        heterogeneous signatures are honored here rather than normalized). Keeps
        the byte-identity proof cheap: no builder body is touched, so the proof reduces to
        "the resolver yields the historical call args."
        """
        if builder_key in (
            "system_overview",
            "per_analysis_summary",
            "scenario_status_appendix",
            "errors_and_warnings",
            "disk_utilization",
            "metadata",
            "workflow_performance",
            "model_selection",
            "dem_processing",
        ):
            return {"input_flag": input_flag, "ctx": ctx}
        if builder_key in ("per_sim", "per_sim_per_member", "eda_compute_sensitivity"):
            return {"ctx": ctx}  # wildcard over event_id (per_sim) / no wildcards (eda); no input_flag
        if builder_key == "sensitivity_benchmarking":
            # positional independent_vars, forwarded from predicate_inputs (the
            # value the master/reprocess call sites already thread); NO input_flag.
            return {"independent_vars": inputs["independent_vars"], "ctx": ctx}
        raise KeyError(f"unknown builder_key for call-kwargs resolution: {builder_key!r}")

    def _emit_active_set_plot_rules(
        self,
        reporting_set,
        *,
        input_flag: str,
        ctx: "RuleEmissionContext | None" = None,
        predicate_inputs: dict | None = None,
        interleave_after_unconditional=None,
        disabled: "list[str] | None" = None,
    ) -> str:
        """Emit every plot rule for the active reporting set, in set order.

        The set's `renderer_selection` is the single source of which renderers fire
        and in what order; each entry names a builder method (by key) and an
        optional predicate_key gating conditional renderers (benchmarking, per_member).
        `input_flag` is threaded per generator (multisim: e_consolidate_complete;
        master/reprocess: f_consolidate_experiment_complete).

        `interleave_after_unconditional` is a zero-arg callable flushed
        ONCE immediately before the first predicate-keyed entry — so the export
        rule lands BETWEEN the unconditional and conditional renderers at
        master/reprocess, byte-matching the pre-refactor emission order. Multisim
        (no conditional entries) passes None and keeps a trailing export sibling.

        `disabled` (from report_config.disabled_renderers) is the builder_key
        list dropped from emission — checked AFTER the interleave flush so disabling
        a conditional renderer still lands the export rule in its historical slot,
        and in lockstep with the rule all / render_report enumeration filter.
        """
        from hhemt.report_renderers._reporting_sets import renderer_active

        base = getattr(self, "_base_builder", self)
        builders = {
            "system_overview": base._build_plot_rule_block_system_overview,
            "per_sim": base._build_plot_rule_block_per_sim,
            "per_analysis_summary": base._build_plot_rule_block_per_analysis_summary,
            "scenario_status_appendix": base._build_plot_rule_block_scenario_status_appendix,
            "errors_and_warnings": base._build_plot_rule_block_errors_and_warnings,
            "disk_utilization": base._build_plot_rule_block_disk_utilization,
            "metadata": base._build_plot_rule_block_metadata,
            "workflow_performance": base._build_plot_rule_block_workflow_performance,
            "per_sim_per_member": getattr(self, "_build_plot_rule_block_per_sim_per_member", None),
            "sensitivity_benchmarking": getattr(self, "_build_plot_rule_block_sensitivity_benchmarking", None),
            "eda_compute_sensitivity": getattr(self, "_build_plot_rule_block_eda_compute_sensitivity", None),
            "model_selection": self._build_plot_rule_block_model_selection,
            "dem_processing": self._build_plot_rule_block_dem_processing,
        }
        out = ""
        inputs = predicate_inputs or {}
        interleaved = False
        for sel in reporting_set.renderer_selection:
            if sel.predicate_key is not None:
                # First conditional entry: flush the interleave hook (export rule)
                # so it lands BETWEEN the unconditional and conditional renderers.
                # Flushed BEFORE the predicate check — matching today's
                # unconditional export emission (the export fires regardless of
                # whether the first conditional renderer's predicate passes).
                if interleave_after_unconditional is not None and not interleaved:
                    out += interleave_after_unconditional()
                    interleaved = True
                if not self._RENDERER_PREDICATES[sel.predicate_key](inputs):
                    continue
            # Per-plot disable — skip a renderer the config turned off, so
            # emission matches the rule all / render_report enumeration filter.
            if not renderer_active(sel.builder_key, disabled):
                continue
            builder = builders[sel.builder_key]
            if builder is None:  # conditional builder absent on the base builder
                continue
            out += builder(**self._builder_call_kwargs(sel.builder_key, input_flag, ctx, inputs))
        return out

    def _build_plot_rule_block_model_selection(self, *, input_flag, ctx=None) -> str:
        """Emit the four model-selection templates through the standard rule writer."""
        from hhemt.config.report import validate_model_selection_base

        analysis = getattr(self, "experiment", None) or self.analysis
        cfg_report = getattr(analysis, "_cfg_report", None) or analysis.cfg_analysis.report
        validate_model_selection_base(cfg_report, analysis.sensitivity.class_table)
        if ctx is None:
            base = getattr(self, "_base_builder", self)
            ctx = base._make_rule_emission_context(static_backend=base._get_report_cfg_static_backend())
        return "".join(
            _emit_plot_rule(
                RuleSpec(
                    rule_name=tmpl.rule_name,
                    renderer_module=tmpl.renderer_module,
                    input_flags=(input_flag,),
                    output_path_template=tmpl.output_path_template,
                    source_paths=(),
                    sources_from_manifest=True,
                    wildcards=(),
                    extra_cli_flags=(),
                    extra_params=(),
                    report_kwargs=dict(tmpl.report_kwargs),
                    resources_yaml=tmpl.resources_yaml,
                    log_path_template=tmpl.log_path_template,
                    input_label="master",
                ),
                ctx,
            )
            for tmpl in self._model_selection_templates()
        )

    def _model_selection_templates(self):
        from hhemt.report_renderers._reporting_sets import renderer_active

        analysis = getattr(self, "experiment", None) or self.analysis
        if not renderer_active("model_selection", self._resolve_disabled_renderers(analysis)):
            return ()
        active = self._resolve_active_reporting_set(analysis)
        return tuple(
            tmpl
            for selection in active.renderer_selection
            if selection.builder_key == "model_selection"
            for tmpl in selection.rule_spec_template
        )

    def _dem_processing_templates(self):
        """The active set's ``dem_processing`` templates, or ``()`` when the set omits it or the key is disabled.

        The one answer the emission site and every ``rule all`` / ``render_report`` enumeration read, so a page
        is enumerated exactly when a rule writes it.
        """
        from hhemt.report_renderers._reporting_sets import renderer_active

        analysis = getattr(self, "experiment", None) or self.analysis
        if not renderer_active("dem_processing", self._resolve_disabled_renderers(analysis)):
            return ()
        active = self._resolve_active_reporting_set(analysis)
        return tuple(
            tmpl
            for selection in active.renderer_selection
            if selection.builder_key == "dem_processing"
            for tmpl in selection.rule_spec_template
        )

    def _build_plot_rule_block_dem_processing(self, *, input_flag, ctx=None) -> str:
        """Emit the DEM processing section's rule (DR-11) from the active set's template.

        The rule reads only the analysis-bound copy of the surface provenance record, ``surface_record.json``, and
        renders an absent banner when the analysis holds none. Every fact comes from ``_TMPL_DEM_PROCESSING``, so
        the registry and this rule cannot drift.
        """
        if ctx is None:
            base = getattr(self, "_base_builder", self)
            ctx = base._make_rule_emission_context(static_backend=base._get_report_cfg_static_backend())
        return "".join(
            _emit_plot_rule(
                RuleSpec(
                    rule_name=tmpl.rule_name,
                    renderer_module=tmpl.renderer_module,
                    input_flags=(input_flag,),
                    output_path_template=tmpl.output_path_template,
                    source_paths=(),
                    sources_from_manifest=True,
                    wildcards=(),
                    extra_cli_flags=(),
                    extra_params=(),
                    report_kwargs=dict(tmpl.report_kwargs),
                    resources_yaml=tmpl.resources_yaml,
                    log_path_template=tmpl.log_path_template,
                ),
                ctx,
            )
            for tmpl in self._dem_processing_templates()
        )


class SnakemakeWorkflowBuilder(_ReportingSetDispatchMixin):
    """
    Builder class for generating and executing Snakemake workflows.

    This class encapsulates all Snakemake-related functionality including:
    - Snakefile content generation
    - Dynamic configuration generation
    - Local execution
    - SLURM/HPC execution

    Parameters
    ----------
    analysis : TRITONSWMM_analysis
        The parent analysis object containing configuration and paths
    """

    def __init__(self, analysis: "TRITONSWMM_analysis"):
        """
        Initialize the workflow builder.

        Parameters
        ----------
        analysis : TRITONSWMM_analysis
            The parent analysis object containing configuration and paths
        """
        self.analysis = analysis
        self.cfg_analysis = analysis.cfg_analysis
        self.system = analysis._system
        # The per-HPC-system config (None when no
        # --hpc-system-config was supplied). The batch_job emitter resolution
        # helpers prefer it when present and fall back to the legacy
        # cfg_analysis/cfg_system reads otherwise (byte-identical when None).
        self.cfg_hpc_system = analysis.cfg_hpc_system
        self.analysis_paths = analysis.analysis_paths
        # Prefer an explicit interpreter path for generated shell commands.
        # If analysis stores a generic command ("python"/"python3"), use
        # the current interpreter running this process to avoid PATH issues.
        configured_python = str(analysis._python_executable)
        if configured_python in {"python", "python3"}:
            self.python_executable = sys.executable
        else:
            self.python_executable = configured_python
        # Runtime retry overrides. Set by
        # submit_workflow before generate_snakemake_config runs; None means "read the
        # config knob". Stored on the builder rather than threaded through
        # generate_snakemake_config's ~5 call sites. _simulate resolves at
        # the per-rule retries: on the simulate rules; _other at the global restart-times
        # baseline that directive-less rules inherit.
        self._override_hpc_restart_times_simulate: int | None = None
        self._override_hpc_restart_times_other: int | None = None

        # The resolved execution LOCUS (local vs slurm) of the
        # emitted Snakefile. Set by submit_workflow's standard branch (and the
        # sensitivity submit_workflow, on this base builder) AFTER mode
        # resolution and BEFORE generate_snakefile_content /
        # generate_master_snakefile_content runs. None => not resolved (a direct
        # generate_* call, e.g. the byte-identity tests) — the report-tail
        # partition predicate then keys on the multi_sim_run_method label alone,
        # keeping direct-generate output byte-identical. Mirrors the
        # _override_hpc_restart_times_* pattern above: a submit-time-resolved
        # value stored on the builder instead of threaded through the ~10
        # _make_rule_emission_context callers.
        self._resolved_execution_locus: Literal["local", "slurm"] | None = None

        # The container prefix for the PROCESS rungs only (sim rungs wrap inside
        # run_simulation.py; plot/consolidate/render stay native). Empty in native
        # mode, so native-mode generated Snakefiles carry no prefix at all.
        _cspec = resolve_container_spec(self.cfg_hpc_system)
        if getattr(self.cfg_analysis, "execution_environment", "native") == "container" and _cspec is not None:
            # The process rung MUST bind analysis_dir (+ cluster binds) — the
            # in-container process runner loads configs (firing _check_paths_exist on
            # host paths) and reads out_*/writes processed/+_status under analysis_dir,
            # which on Frontier ($MEMBERWORK) / Rivanna (/scratch) is OUTSIDE Apptainer's
            # default $HOME/CWD binds. This mirrors the sim rung's bind; without it
            # container-mode processing fails at config-load or write on every real cluster.
            _adir = self.analysis_paths.analysis_dir
            _proc_binds = ",".join(
                [
                    *_cspec.binds,
                    *system_directory_bind(self.system.cfg_system.system_directory, _cspec.binds),
                    f"{_adir}:{_adir}",
                ]
            )
            # `apptainer` is module-only on some clusters (Rivanna): it is NOT on
            # PATH on a compute node, so a process rule that does not load the
            # module dies `apptainer: command not found` (exit 127) BEFORE the
            # shell's `> {log} 2>&1` produces anything — the 0-byte-rule-log
            # signature seen on Rivanna runs 17095105 and 17096574. The sim rung
            # already prepends this (run_simulation.TRITONSWMM_run.prepare_simulation_command's apptainer
            # module prepend); the process rung
            # did not, so the two container entry points disagreed and only the
            # sim one was self-sufficient. Empirically confirmed: `srun … bash -c
            # 'command -v apptainer'` on a standard-partition compute node with no
            # module load returns nothing. Guarded on the field, so a cluster that
            # declares no apptainer_module (Frontier's Cray path) emits byte-
            # identically to before; native mode is untouched (prefix stays "").
            _mod = f"module load {_cspec.apptainer_module}; " if _cspec.apptainer_module else ""
            _sif = resolve_sif(
                _cspec.sif_root, self.analysis._sif_identity_for(self.cfg_analysis.hpc_ensemble_partition)
            )
            self._container_process_prefix = f'{_mod}export APPTAINER_BIND="{_proc_binds}"; apptainer exec {_sif} '
            # The interpreter must resolve INSIDE the image. self.python_executable
            # is the DRIVER's host interpreter (sys.executable, set in __init__) and dies
            # `FATAL: stat …: no such file or directory` under apptainer exec.
            # `-I` (isolated) on the CONTAINER token ONLY. It implies -E (ignore
            # PYTHON* env), -s (no user site), and -P (no CWD/script dir), which
            # states the invariant POSITIVELY — this interpreter is isolated from
            # host configuration — instead of enumerating variables to delete.
            # Deletion is not available: measured at apptainer 1.5.0, every
            # APPTAINERENV/--env/--env-file/--no-eval form yields SET-but-empty,
            # --unsetenv does not exist, and --cleanenv is ruled out for this rung: it strips the
            # host environment the cluster's MPI wireup reads inside the container, so MPI launch
            # breaks (the reason extra_exec_args in config/hpc_system.py forbids it as well).
            #
            # CONTAINER-ONLY IS LOAD-BEARING, NOT TIDINESS. -E would break a
            # documented dependency on the NATIVE path: conftest.py's Layer-2 PYTHONPATH
            # export reaches every subprocess, and cli._root's docstring records
            # that the runner __main__ blocks "inherit PYTHONPATH from the parent."
            # Applying -I natively makes every worktree checkout and the pytest synth
            # tier import the INSTALLED toolkit instead of the tree under test —
            # silently validating the installed copy rather than the edited source.
            # Baking it here rather than at the three `-m ...` emission sites keeps
            # native emission byte-identical and touches no call list.
            self._container_process_python = f"{_cspec.python_in_sif} -I"
        else:
            self._container_process_prefix = ""
            self._container_process_python = ""
        # Native: fall back to this class's own token (sys.executable here,
        # the literal "python" on the sensitivity builder) so native-mode
        # emission stays byte-identical for BOTH classes.
        self._process_python_executable = self._container_process_python or self.python_executable

    def _resolved_simulate_retries(self) -> int:
        """Per-rule ``retries:`` for the simulate rules: override-or-config.

        Mirrors the ``override_hpc_total_nodes`` consume-site idiom. Returns the runtime
        override when set, else the ``hpc_restart_times_simulate`` config knob. Emitted as
        a per-rule ``retries:`` directive on the simulate rule blocks, which OVERRIDES the
        global ``restart-times`` baseline (= ``hpc_restart_times_other``) under snakemake
        9.15.0 precedence (Rule.restart_times, rules.py:158-165).
        """
        return (
            self._override_hpc_restart_times_simulate
            if self._override_hpc_restart_times_simulate is not None
            else self.cfg_analysis.hpc_restart_times_simulate
        )

    def _realised_retry_ceiling_disclosure(self) -> str:
        """The operator-facing statement of what the retry knobs actually bound.

        Returns the text rather than printing it so the claim is assertable by a test
        without capturing stdout -- the disclosure's CONTENT is the deliverable and its
        emission is a separate fact.

        Why a disclosure is owed at all: `retries:` is compared against `job.attempt`, an
        in-memory per-process counter, so under `--executor slurm` the declared number
        restarts at each nesting level and the realised ceiling is the PRODUCT across them.
        An operator reading only the declared number reads a bound that does not hold.
        The durable consecutive-failure budget is what makes the TOTAL additive, so the two
        numbers are reported together or the disclosure is misleading by omission.
        """
        per_process = self._resolved_simulate_retries()
        budget = self.cfg_analysis.hpc_consecutive_failure_budget_simulate
        launches_per_process = per_process + 1
        head = (
            f"[Retries] hpc_restart_times_simulate={per_process} is PER SNAKEMAKE PROCESS "
            f"({launches_per_process} solver launches per process, not {launches_per_process} in total); "
            "under --executor slurm the driver and the in-allocation instance each read it, so the "
            "realised ceiling MULTIPLIES across nesting levels."
        )
        if budget <= 0:
            return (
                f"{head} hpc_consecutive_failure_budget_simulate=0 DISABLES the durable gate, so the "
                "total number of solver launches on a deterministically-failing simulation is "
                "UNBOUNDED by this toolkit."
            )
        return (
            f"{head} The durable gate bounds the TOTAL: at most {budget} consecutive terminal "
            "failures per (member, event, model_type) before the runner refuses to launch "
            "(hpc_consecutive_failure_budget_simulate). A walltime kill is not a terminal failure "
            "and does not count against it."
        )

    def _disclose_realised_retry_ceiling(self) -> None:
        """Print the realised-ceiling disclosure once per submit-path invocation.

        Sited in ``_pre_snakemake_invocation_guards`` because every Snakemake-submitting path
        routes through that helper (it is threaded into every submit-path call site), which
        makes it the one chokepoint where a per-submission disclosure cannot be reached around.
        """
        print(self._realised_retry_ceiling_disclosure(), flush=True)

    def _sweep_failed_rules(self, analysis_dir: Path, snakemake_stderr: str = "") -> list[dict]:
        """Enumerate permanently-failed rules after a --keep-going run.

        Layered source: (1) _status/_failed/*.json markers (precise rule_token +
        jobid + reason; written by the sim/wait/delete runners' try/finally)
        for the sim class; (2) a Snakemake-stderr scan for
        ``Error in rule (\\w+):`` to catch the process/consolidate/plot/render
        classes that emit NO _failed/ marker (their shells do not run the
        submission-sentinel try/finally). Union the two.
        """
        records: list[dict] = []
        seen: set[str] = set()
        failed_dir = analysis_dir / "_status" / "_failed"
        if failed_dir.is_dir():
            for marker in sorted(failed_dir.glob("*.json")):
                try:
                    rec = json.loads(marker.read_text())
                except (json.JSONDecodeError, OSError):
                    rec = {"rule_token": marker.stem, "reason": "unparseable marker"}
                # The sim runner's payload carries no rule_token (only the wait runner's
                # does); the token is the marker's file name, so it is stamped from the stem.
                # Without it the record reaches partial_failures unnamed and prints as "?".
                if isinstance(rec, dict) and not rec.get("rule_token"):
                    rec = {**rec, "rule_token": marker.stem}
                records.append(rec)
                seen.add(rec.get("rule_token", marker.stem))
        # A marker token names an EVENT of a sim rule (run_{model}_evt-{id}, or
        # simulation_{key}_member_{mid}_evt-{id} for a sensitivity member), while the log names the
        # RULE (run_{model}, or simulation_{key}_member_{mid}_evt_{id}). Equality between the two
        # never holds, so a sim failure that wrote a marker would otherwise be reported twice.
        marker_tokens = [tok for tok in seen if isinstance(tok, str)]
        failed_from_log, _retried = parse_snakemake_job_outcomes(snakemake_stderr)
        for rec in failed_from_log:
            name = rec["rule_token"]
            if name in seen:
                continue
            if any(tok.startswith(f"{name}_evt-") for tok in marker_tokens):
                continue
            if name.startswith("simulation_") and any(tok.startswith("simulation_") for tok in marker_tokens):
                continue
            records.append(rec)
        return records

    def _augment_result_with_partial_failures(self, result: dict, log_text: str | None = None) -> dict:
        """Sweep permanently-failed rules into a blocking-mode submit result.

        Reads the merged stdout+stderr Snakemake log (``result["snakemake_logfile"]``,
        written with ``stderr=subprocess.STDOUT``) and unions it with the
        ``_status/_failed/`` markers via :meth:`_sweep_failed_rules`. Sets
        ``result["partial_failures"]`` and forces ``success=False`` when non-empty so a
        single non-retryable failure no longer passes silently after --keep-going let the
        rest of the DAG complete.

        Call ONLY on code paths that block on the Snakemake subprocess return (``local``;
        ``1_job_many_srun_tasks`` with ``wait_for_completion=True``). A detached run
        (``batch_job`` tmux, or 1-job sbatch-and-return) has no in-process completion
        point — sweeping there reads an in-progress/empty ``_failed/`` dir and reports a
        false-clean, so detached runs are not swept here.

        ``log_text``, when given, is the Snakemake log to sweep in place of reading
        ``result["snakemake_logfile"]``: the waited single-job path assembles its text from
        several files, and re-reading one of them would discard the rest. The result also
        gains ``retried_to_success``, the jobs Snakemake restarted and then finished. It is
        a disclosure only and never sets or reads ``success``.
        """
        if not isinstance(result, dict):
            return result
        if log_text is None:
            log_text = ""
            logfile = result.get("snakemake_logfile")
            if logfile:
                try:
                    log_text = Path(logfile).read_text()
                except OSError:
                    log_text = ""
        partial_failures = self._sweep_failed_rules(
            self.analysis_paths.analysis_dir,
            snakemake_stderr=log_text,
        )
        was_success = result.get("success")
        result["partial_failures"] = partial_failures
        result["retried_to_success"] = parse_snakemake_job_outcomes(log_text)[1]
        if partial_failures:
            result["success"] = False
            tokens = ", ".join(r.get("rule_token", "?") for r in partial_failures)
            # The producer rewrites the sentence when it flips the verdict, so every
            # consumer (the CLI reporter, WorkflowResult.__str__, a notebook printing
            # result.message) tells the same truth instead of "completed successfully".
            sweep_sentence = (
                f"{len(partial_failures)} rule(s) permanently failed under --keep-going "
                f"(the rest of the DAG completed): {tokens}"
            )
            # A result that already failed carries its own message (the local runner's return code,
            # log path and error blocks), and replacing it would discard the only text naming the
            # cause; a result that had succeeded carries a "completed successfully" sentence that
            # the flip makes false, so that one is replaced.
            incoming = result.get("message") if was_success is False else None
            result["message"] = f"{sweep_sentence}\n{incoming}" if incoming else sweep_sentence
            print(
                f"[Workflow] {len(partial_failures)} rule(s) permanently failed "
                f"(--keep-going let the rest complete): {tokens}",
                flush=True,
            )
        return result

    def _get_conda_env_path(self) -> Path:
        """Get absolute path to conda environment file.

        The path is embedded in generated Snakefiles via the 'conda:' directive, but
        --use-conda is not currently passed to Snakemake, so the directive is inert.
        The two-environment split is aspirational; this file is currently the single
        working environment for all toolkit work.
        """
        triton_toolkit_root = Path(__file__).parent.parent.parent
        return triton_toolkit_root / "workflow" / "envs" / "hhemt.yaml"

    def _get_snakemake_base_cmd(self) -> list[str]:
        """Return command prefix for invoking Snakemake.

        Prefer `python -m snakemake` so execution works even when the
        `snakemake` console script is not on PATH.

        Every Snakemake launch from Python builds its command from this method, so the
        BLAS/OpenMP thread guard is applied here once, as an ``env VAR=1`` prefix limited to
        the variables the user has not set (see ``SNAKEMAKE_THREAD_GUARD_VARS``). Passing
        ``env=`` at each ``subprocess`` call instead would leave a new launch site unguarded
        until someone remembered it.
        """
        guard = snakemake_thread_guard_assignments()
        prefix = ["env", *guard] if guard else []
        return [*prefix, sys.executable, "-m", "snakemake"]

    def _check_and_clear_snakemake_lock(
        self,
        snakefile_path: Path,
        dry_run: bool,
        verbose: bool = True,
        working_dir: Path | None = None,
        skip_lock_check: bool = False,
    ) -> None:
        """Check for a stale Snakemake lock and prompt the user to clear it.

        Snakemake leaves lock files in .snakemake/locks/ when a workflow is
        killed (e.g. SLURM time limit). If not cleared before the next run,
        Snakemake exits immediately with LockException, wasting any queued
        compute allocation.

        Skipped when dry_run=True — dry runs don't submit anything, so a lock
        is not dangerous, and the real submission call will check again.

        Parameters
        ----------
        snakefile_path : Path
            Path to the Snakefile (used to build the --unlock command).
        dry_run : bool
            If True, skip the lock check entirely.
        verbose : bool
            If True, print status messages.
        working_dir : Path | None, default None
            Snakemake working directory whose ``.snakemake/locks/`` subtree
            should be cleared. When ``None`` (the run/submit default), falls
            through to ``self.analysis_paths.analysis_dir`` — the existing
            behavior, unchanged. The reprocess path shares the main
            ``analysis_dir/.snakemake/`` and instead passes
            ``skip_lock_check=True`` (the lock check is bypassed for reprocess;
            the orchestrator-liveness gate is the concurrency authority).
        skip_lock_check : bool, default False
            When True, return before the lock check (and its interactive
            ``input()`` prompt) entirely. The reprocess path passes True
            because ``--nolock`` governs only the Snakemake subprocess and does
            not shadow this toolkit-side prompt; the ``_status/_orchestrator/``
            liveness gate is the reprocess concurrency authority. The run/submit
            path passes False (the default), so its behavior is byte-identical.

        Raises
        ------
        WorkflowError
            If lock files are found and the user declines to unlock, or if
            snakemake --unlock itself fails.
        """
        if dry_run:
            return
        if skip_lock_check:
            # Reprocess path: the orchestration-liveness sentinel — not the
            # Snakemake lock — is the concurrency authority, and --nolock is on
            # the reprocess subprocess. Skip the toolkit-side lock check so the
            # interactive input() prompt below is never reached in a non-TTY.
            return
        wd = working_dir if working_dir is not None else self.analysis_paths.analysis_dir
        snakemake_state = wd / ".snakemake"
        # Non-interactive test path: silently rmtree locks/ AND incomplete/ and
        # re-create log/ for the tee target. Interactive CLI invocations leave
        # the env var unset and fall through to the prompt below; batch
        # submissions have no TTY and are refused there with an actionable
        # unlock command rather than prompting.
        # The unconditional pre-snakemake clear is routed through this site so
        # test fixtures do not need to clear separately. metadata/ is deliberately
        # untouched: start_from_scratch=True wipes the entire analysis_dir on
        # the from-scratch path, and on the cached path metadata must persist
        # for rerun-triggers to work.
        import os

        if os.environ.get(_NON_INTERACTIVE_LOCK_CLEAR_ENV) == "1":
            for sub in ("locks", "incomplete"):
                target = snakemake_state / sub
                if target.exists():
                    # EXEMPT-DU: lock-file-cleanup
                    fast_rmtree(target)
            (snakemake_state / "log").mkdir(parents=True, exist_ok=True)
            return
        locks_dir = snakemake_state / "locks"
        lock_files = list(locks_dir.glob("*.lock")) if locks_dir.exists() else []
        if not lock_files:
            return

        lock_names = ", ".join(f.name for f in lock_files)
        print(
            f"[Snakemake] WARNING: Stale lock files detected in {locks_dir}:",
            flush=True,
        )
        print(f"[Snakemake]   {lock_names}", flush=True)
        print(
            "[Snakemake] This usually means a previous job was killed before Snakemake "
            "could clean up.\n"
            "[Snakemake] Only unlock if no other Snakemake process is currently running "
            "in this directory.",
            flush=True,
        )

        if not sys.stdin.isatty():
            # cd into wd: the Snakemake lock is keyed on the WORKING DIRECTORY,
            # and this method's own unlock runs with cwd=wd below. Without the
            # cd the printed command is un-pasteable on the run path (the
            # operator is never in analysis_dir) and SILENTLY WRONG on the
            # delete path, where wd is analysis_dir/.snakemake_delete/ but
            # snakefile_path.parent is analysis_dir/ — it would unlock the
            # wrong namespace and exit 0. snakefile_path is always absolute.
            manual_cmd = f"cd {wd} && {sys.executable} -m snakemake --unlock --snakefile {snakefile_path}"
            raise WorkflowError(
                phase="pre-submission lock check",
                return_code=1,  # sentinel: non-interactive stdin (WorkflowError requires int)
                stderr=(
                    "Stale Snakemake locks require confirmation, but stdin is not a "
                    "TTY (batch submission). If no other Snakemake process is running "
                    f"in this directory, unlock and resubmit:\n  {manual_cmd}"
                ),
            )

        response = input("[Snakemake] Run snakemake --unlock and proceed? [y/N]: ").strip()
        if response.lower() != "y":
            # Same wd-scoping rationale as the non-TTY branch above.
            manual_cmd = f"cd {wd} && {sys.executable} -m snakemake --unlock --snakefile {snakefile_path}"
            raise WorkflowError(
                phase="pre-submission lock check",
                return_code=1,  # sentinel: user aborted (WorkflowError requires int)
                stderr=(
                    "Workflow submission aborted. If no other Snakemake process is "
                    f"running, unlock manually and retry:\n  {manual_cmd}"
                ),
            )

        unlock_cmd = self._get_snakemake_base_cmd() + [
            "--unlock",
            "--snakefile",
            str(snakefile_path),
        ]
        if verbose:
            print(f"[Snakemake] Running: {' '.join(unlock_cmd)}", flush=True)

        result = subprocess.run(
            unlock_cmd,
            cwd=str(wd),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise WorkflowError(
                phase="snakemake --unlock",
                return_code=result.returncode,
                stderr=result.stderr,
            )
        if verbose:
            print("[Snakemake] Unlock successful. Proceeding.", flush=True)

    def _reconcile_inflight_submissions(self, analysis_dir: Path | None = None) -> list[tuple[str, str]]:
        """At-most-once-execution guard: reconcile prior-driver simulation submissions.

        Sweeps the ``_status/_submitted/`` sentinel directory and classifies
        each sentinel via :meth:`_classify_via_state_markers` (sentinel-only
        liveness — no SLURM CLI). Completed/failed sentinels are reclaimed
        (deleted) by the classifier; sentinels with neither marker are returned
        as the alive set so the caller can substitute wait-rules for run-rules
        at Snakefile-build time (graceful rerun).

        Fast path: returns immediately with zero SLURM calls when no
        sentinels exist (the common case for fresh analyses).

        Parameters
        ----------
        analysis_dir : Path | None, default None
            Analysis directory whose ``_status/`` subtree is swept. ``None``
            uses ``self.analysis_paths.analysis_dir`` (multisim / master). The
            sensitivity path passes each per-member dir
            (``master/members/{analysis_id}``) because sensitivity markers
            live under the member dir, not the master dir.

        Returns
        -------
        list of (rule_token, slurm_jobid) tuples
            The alive set: submitted-sentinels for which neither a completed
            nor a failed marker has appeared. Empty when no in-flight work
            remains.
        """
        base_dir = analysis_dir if analysis_dir is not None else self.analysis_paths.analysis_dir
        submitted_dir = base_dir / "_status" / "_submitted"
        sentinels = sorted(submitted_dir.glob("*.json")) if submitted_dir.exists() else []

        # PENDING-recovery via the toolkit-written _queued/ sentinels: discover SLURM-accepted-but-still-PENDING
        # sims. The worker writes _status/_submitted/ only at process START, so a job
        # SLURM accepted but has not yet started leaves NO _submitted/ sentinel — a
        # driver-death-then-rerun would otherwise DOUBLE-submit it. The toolkit wrote
        # _status/_queued/{rule_token}.json for the planned sim-token set at submit; a
        # token still in _queued/ NOT yet superseded by _submitted/_completed/_failed
        # is a still-queued sim to hold (wait-rule), not resubmit.
        queued_dir = base_dir / "_status" / "_queued"
        queued_tokens = sorted(p.stem for p in queued_dir.glob("*.json")) if queued_dir.is_dir() else []

        def _still_queued(tok: str) -> bool:
            # existence-semantic predicate: the _status/{_submitted,_completed,_failed,
            # _queued}/ sentinel classes record that a state-transition occurred
            # (presence == transition), distinct from the _already_written()/
            # processing-log CONTENT-success gate used for processed outputs — raw
            # .exists() is the correct predicate here.
            return not any(
                (base_dir / "_status" / d / f"{tok}.json").exists() for d in ("_submitted", "_completed", "_failed")
            )

        pending_tokens = [t for t in queued_tokens if _still_queued(t)]

        # Fast path: a genuinely-fresh analysis (no _submitted/ sentinels AND no
        # still-_queued/ tokens) returns [] with ZERO sacct calls. A previously-
        # submitted analysis with an empty _submitted/ but live _queued/ tokens must
        # NOT fast-return — it falls through to the PENDING-recovery sweep below.
        if not sentinels and not pending_tokens:
            return []  # fast path: no alive set

        # Graceful rerun: classify via sentinel state markers (no SLURM CLI).
        # The wait-rule emission layer consumes the alive set to substitute
        # wait-on-sentinel rules for the in-flight set.
        marker_less = self._classify_via_state_markers(sentinels, reclaim_completed=True, analysis_dir=base_dir)
        # Authoritatively classify the marker-less set via ONE batched
        # sacct call so a dead-without-marker token is never held alive (and
        # never holds a wait-rule open until the hpc_max_wait_for_inflight_min
        # backstop fires). DEAD tokens are reclaimed here.
        alive, cleared = self._classify_stale_via_sacct(marker_less, analysis_dir=base_dir)
        if cleared:
            print(
                f"[reconcile] R-STALE: cleared {len(cleared)} stale SLURM token(s) — "
                f"these jobs terminated WITHOUT emitting a success/failure marker and "
                f"INDICATE A BUG TO INVESTIGATE:",
                flush=True,
            )
            for rule_token, jid, state, reason in cleared:
                print(
                    f"[reconcile]   {rule_token} (job {jid}): {state}"
                    f"{f' ({reason})' if reason and reason != 'None' else ''}",
                    flush=True,
                )

        # Merge PENDING-recovered tokens (from the toolkit-written _queued/
        # sentinels) into the alive set so the emission layer substitutes
        # wait_for_{token} rules for still-queued sims. Applied in the SHARED
        # reconcile so the multisim and sensitivity emission sites both inherit it. Each recovered token is a canonical
        # rule-token (the toolkit wrote _queued/{rule_token}.json), so it flows
        # through _emit_wait_for_sim_rule_block unchanged — no comment:-token
        # normalization is needed. Token-keyed dedup:
        # a _submitted/-derived (token, jobid) entry ALWAYS wins over a _queued/-
        # derived (token, "") for the same logical token — a hard-kill between the
        # runner's os.replace and its _queued/ unlink can transiently leave BOTH —
        # so the emission layer never sees one token twice with divergent jobids.
        recovered = self._recover_pending_from_queued(pending_tokens, base_dir)
        _alive_tokens = {t for t, _ in alive}
        alive = alive + [r for r in recovered if r[0] not in _alive_tokens]

        if alive:
            print(
                f"[reconcile] v2 graceful-rerun: {len(alive)} in-flight rule(s) "
                f"detected via sentinel state markers; emitting wait-rules in lieu "
                f"of resubmit. Rule tokens: {sorted(t for t, _ in alive)}",
                flush=True,
            )
        return alive

    def _recover_pending_from_queued(self, pending_tokens: list[str], base_dir: Path) -> list[tuple[str, str]]:
        """PENDING-recovery: classify still-_queued/ tokens (a sim
        SLURM accepted but whose worker has not written _submitted/ yet) by
        WHO-OWNS-THE-SBATCH, returning the alive subset as (rule_token, slurm_jobid)
        tuples for merge into the reconcile alive set.

        - Toolkit-owns-sbatch (the _queued/ payload carries an allocation jobid, e.g.
          Frontier 1_job_many_srun_tasks): classify via _sacct_states_batched with the
          SAME srun-step aliasing guard as _classify_stale_via_sacct (a shared
          allocation jobid is aliasing-unsafe). DEAD -> drop the _queued/ sentinel
          (re-runs); ALIVE or sacct-UNKNOWN -> hold, returning (token, jid).
        - Executor-owns-sbatch (payload jobid null, e.g. UVA & all --executor slurm
          batch_job — the executor assigns per-rule ids the toolkit never sees):
          hold-on-PRESENCE, returning (token, ""), bounded by the mtime-age fail-safe
          — a _queued/ older than the hpc_max_wait_for_inflight_min ceiling is a stale
          orphan, dropped (re-runs).

        NO sacct --name= run-UUID cross-check is made: the executor's run-UUID JobName
        is not toolkit-controllable, and no toolkit-minted job identity exists to match
        on instead. Returns [] for an empty input with no sacct call."""
        if not pending_tokens:
            return []
        queued_dir = base_dir / "_status" / "_queued"
        # NOT _max_plausible_job_lifetime_min. That helper is documented as an upper
        # bound on how long a sim could RUN (hpc_total_job_duration_min + 30), and a
        # _queued/ sentinel by definition names a job that has NOT started -- its age
        # is QUEUE time, which is unrelated to and routinely far exceeds run time.
        # Measured 2026-08-29: the Frontier benchmarking arm sets
        # hpc_total_job_duration_min=360, giving a 390-min age-out against observed
        # ~3-day queue waits, so every surviving queued job would have been dropped
        # here and RE-SUBMITTED -- the double submission this mechanism exists to
        # prevent, caused by this mechanism. The correct bound is the operator's own
        # give-up ceiling, which is also the wait-rule's poll cap, so the reconcile
        # and the rule it emits cannot disagree.
        cap_min = self.cfg_analysis.hpc_max_wait_for_inflight_min
        max_plausible_s = cap_min * 60

        # Rewrite planned-only sentinels with the jobid the executor was
        # OBSERVED to submit (tmux log), and drop the planned-never-submitted ones. No-op when
        # no tmux log exists (local mode / pruned logs) — see _rekey_queued_from_tmux_logs.
        # SCOPE NOTE (sensitivity path): the master builder calls this reconcile once per sub
        # with base_dir=_sub_dir, so queued_dir is the SUB's while the log dir and run uuids
        # below are the MASTER's — one driver, one tmux log, which is where every sub's
        # submissions were printed.
        _log_dir = self.analysis_paths.analysis_log_directory
        pending_tokens = _rekey_queued_from_tmux_logs(queued_dir, list(pending_tokens), _log_dir)
        if not pending_tokens:
            return []
        # Run-UUID backstop: the live PD/R/CG set under every run uuid this analysis has used.
        # None = squeue unavailable -> not consulted (mtime tier governs), never "nothing live".
        _squeue_live = _squeue_live_jobids(self._tmux_slurm_run_uuids())

        # Read each payload's allocation jobid (None = executor-owns / unreadable).
        jobid_by_token: dict[str, str | None] = {}
        for tok in pending_tokens:
            try:
                payload = json.loads((queued_dir / f"{tok}.json").read_text())
                jobid_by_token[tok] = str(payload.get("slurm_jobid") or "") or None
            except (json.JSONDecodeError, OSError):
                jobid_by_token[tok] = None

        # Toolkit-owns set: ONE batched sacct call (only when jobid-bearing
        # pending tokens exist; an executor-owns-only / fresh set makes no call).
        toolkit_owned_jids = [j for j in jobid_by_token.values() if j]
        states = _sacct_states_batched(toolkit_owned_jids) if toolkit_owned_jids else {}
        # The srun-step aliasing guard for the _queued/ set too: a jobid shared by
        # >=2 pending tokens is not per-token authoritative -> mtime fail-safe.
        _jid_counts = Counter(toolkit_owned_jids)
        _aliased_jids = {j for j, c in _jid_counts.items() if c >= 2}

        recovered: list[tuple[str, str]] = []
        for tok in pending_tokens:
            jid = jobid_by_token[tok]
            qpath = queued_dir / f"{tok}.json"
            if jid and jid not in _aliased_jids:
                row = states.get(jid)
                if row is not None:
                    state, _exit, _reason = row
                    if state in _SACCT_DEAD_STATES:
                        # EXEMPT-DU: status-dir-cleanup
                        qpath.unlink(missing_ok=True)  # dead -> re-run
                        continue
                    recovered.append((tok, jid))  # alive (toolkit-owns)
                    continue
                # jid present but sacct-UNKNOWN -> run-UUID squeue tier, then mtime.
                if _squeue_live is not None:
                    if jid in _squeue_live:
                        recovered.append((tok, jid))  # PENDING/RUNNING under this run's uuid
                        continue
                    # EXEMPT-DU: status-dir-cleanup
                    qpath.unlink(missing_ok=True)  # known-absent from SLURM -> re-run
                    continue
            # executor-owns (jid None) OR aliased OR sacct-UNKNOWN: presence + mtime.
            try:
                age_s = time.time() - qpath.stat().st_mtime
            except OSError:
                age_s = max_plausible_s + 1
            if age_s >= max_plausible_s:
                # EXEMPT-DU: status-dir-cleanup
                qpath.unlink(missing_ok=True)  # stale orphan -> re-run (mtime-age fail-safe)
                continue
            recovered.append((tok, jid or ""))  # held on presence
        return recovered

    def _planned_sim_tokens(self) -> list[str]:
        """The planned sim rule-tokens, read from the ONE run plan (ADR-4, DR-12).

        The plan owns the (scenario, adapter) cross product, so this writer no longer recomputes
        it: the token form ``run_{key}_evt-{event_id}`` is the registry's persisted ``run_token``
        template, byte-identical to ``run_simulation_runner.py``'s ``_rule_token`` (literal evt-).
        """
        from hhemt.run_plan import run_plan

        return list(run_plan(self.analysis).tokens)

    def _write_queued_sentinels(self, planned_tokens: list[str], alloc_jobid: str | None, analysis_dir: Path) -> None:
        """PENDING-recovery writer: at submit, AFTER the snakemake
        submission call returns success (written after launch, so a pre-launch
        exception leaves no orphan), write _status/_queued/{rule_token}.json for every
        planned sim rule-token so a still-PENDING sim is discoverable at the next
        _reconcile_inflight_submissions BEFORE its worker writes _submitted/.

        Compare-and-write (mtime-preserving): the payload carries NO timestamp, so a
        re-submit of the same (token, jobid) is byte-identical and PRESERVES mtime —
        the mtime-age fail-safe (in ``_recover_pending_from_queued``) therefore measures
        age-since-first-submit and ages
        out genuinely-stale orphans even across driver re-invocations (a written_at
        field would bump mtime on every submit and defeat the age-out). Toolkit-owns-
        sbatch (1_job_many_srun_tasks) records the allocation jobid (→ wait-runner
        in-loop probe); executor-owns-sbatch (batch_job) records null. The worker
        unlinks its own _queued/{token}.json at the _submitted/ write (queued→submitted
        handoff). The top-level slurm_jobid key is byte-key-equal to the _submitted/
        payload so wait_for_sentinel_runner._read_submitted_jobid reads it unchanged on
        the _queued/ fallback."""
        qdir = Path(analysis_dir) / "_status" / "_queued"
        qdir.mkdir(parents=True, exist_ok=True)
        for tok in planned_tokens:
            payload = json.dumps({"rule_token": tok, "slurm_jobid": alloc_jobid}, sort_keys=True)
            qpath = qdir / f"{tok}.json"
            try:
                if qpath.read_text() == payload:
                    continue  # byte-identical → preserve mtime (compare-and-write)
            except OSError:
                pass
            tmp = qpath.with_suffix(".json.tmp")
            tmp.write_text(payload)
            tmp.replace(qpath)  # atomic

    def _recover_inflight_via_comment(self, known_jobids: set[str]) -> list[tuple[str, str]]:
        """Recover in-flight simulation jobs missed by the sentinel sweep.

        Catches the lost-sentinel window: a driver that died post-``sbatch``
        but before the worker wrote its sentinel. Queries ``sacct`` for the
        current user's recent jobs and matches the SLURM ``--comment`` field
        the executor plugin sets (``rule_{job.name}_wildcards_{...}``). Live
        jobs whose ids are not already in ``known_jobids`` are returned.

        A "not live" ``squeue`` answer does not omit a job on its own — it is
        CORROBORATED first, via :func:`_corroborate_not_live` (the D1 rule).
        This method's return value IS the delete path's refusal set:
        :meth:`_pre_delete_guards` merges it into ``alive``, so a single
        unconfirmed probe that dropped a job would admit ``analysis.delete()``
        against a live analysis. That is the opposite direction from the
        sentinel classifier's site, where a dropped verdict UNLINKS a file.

        The three corroboration answers resolve HERE as: ``"dead"`` omits the
        job (it is gone), while ``"alive"`` and ``"unknown"`` BOTH include it.
        That differs from :meth:`_classify_live_sentinels`, which holds an
        ``"unknown"`` only until the candidate's own mtime passes
        :func:`_max_plausible_job_lifetime_min`, and the difference is
        deliberate rather than an oversight: that classifier holds per-job
        sentinel FILES and can age them, while THIS scan discovers candidates
        by reading the accounting database and has no per-candidate file whose
        age could bound a hold. No age tier is borrowed here, because the only
        age tier that exists measures a file this site does not have. What
        bounds the hold instead is the operator valve — ``override_in_flight``
        on :meth:`_pre_delete_guards` — and the cost D1 accepts is that a job
        whose accounting record has aged out blocks a delete until an operator
        passes that valve.

        The corroboration's cost is counted in ``sacct`` INVOCATIONS, and it is
        one per not-live candidate rather than one per scan:
        :func:`_corroborate_not_live` is asked once for each comment-matched row
        that ``squeue`` reports not live, and its own docstring's "One batched
        ``sacct`` row, ~15 ms" describes ONE such call — so a delete preflight
        that finds k not-live comment-matched rows spends k of them
        sequentially, where a single ``_sacct_states_batched(candidates)`` call
        could have asked once. Batched rather than per-candidate is REJECTED at
        this site: re-deriving the corroborator's three-state mapping inline
        would be a second source for the rule this chunk exists to centralise,
        and the first query already costs one subprocess launch. Not
        established: the per-invocation latency on a cluster, so k's practical
        bound is stated as a count and never as a wall-clock figure.

        Empirical tripwire: when this recovery branch was written, the
        assumption that ``sacct -o Comment`` returns the executor's
        ``rule_{job.name}_wildcards_{...}`` string had not been confirmed on
        UVA Rivanna or Frontier (not established whether it has been since). To make the
        assumption grep-detectable in HPC stderr logs rather than silently
        elided, this method emits a one-line summary of every invocation
        when sacct returned any rows: how many rows scanned, how many had
        comments matching ``_COMMENT_RULE_PREFIXES``, and how many of those
        were in flight — split, since the D1 corroboration, into those an
        answer saw running and those HELD on an unconfirmable second query,
        because a persistent non-zero held count is the observable that every
        delete on this tree will refuse until an operator passes
        ``override_in_flight``. A persistent ``0 prefix-matched`` line in
        production logs is the signal that the comment-format assumption has
        drifted and the recovery branch has degenerated to a no-op (which falls
        back cleanly to the sentinel-only guard — degradation, not
        incorrectness).

        Parameters
        ----------
        known_jobids
            Job-ids already accounted for by the sentinel sweep; excluded
            from the recovery result to avoid double-counting.

        Returns
        -------
        list of (label, job_id) tuples
            Labels are prefixed with ``comment:`` so the caller can
            distinguish recovery-path hits from sentinel hits in the
            ``WorkflowError`` listing.
        """
        import getpass

        # NOTE: `sacct -u` is hidden-partition-safe. The slurmdbd accounting DB has no
        # partition-visibility filter, so `sacct -u $USER` returns jobs in SLURM Hidden
        # partitions (e.g. UVA shen GPU partitions) where `squeue -u $USER` is blind.
        # Do NOT "fix" this to squeue. (Empirically: sacct returns hidden-partition
        # PENDING rows.)
        out = subprocess.run(
            [
                "sacct",
                "-u",
                getpass.getuser(),
                "-n",
                "-P",
                "-o",
                "JobIDRaw,State,Comment",
            ],
            capture_output=True,
            text=True,
        )
        found: list[tuple[str, str]] = []
        rows_scanned = 0
        prefix_matched = 0
        held_unconfirmed = 0
        if out.returncode == 0:
            for line in out.stdout.splitlines():
                parts = line.split("|")
                if len(parts) < 3:
                    continue
                rows_scanned += 1
                jid, _state, comment = parts[0], parts[1], parts[2]
                if jid in known_jobids:
                    continue
                if not comment.startswith(_COMMENT_RULE_PREFIXES):
                    continue
                prefix_matched += 1
                if _slurm_job_is_live(jid):
                    found.append((f"comment:{comment}", jid))
                    continue
                # Not live per squeue. Corroborate before this job can drop out
                # of the refusal set — only a CONFIRMED death may omit it.
                verdict = _corroborate_not_live(jid)
                if verdict == "alive":
                    # sacct has a non-terminal row: still in the scheduler.
                    found.append((f"comment:{comment}", jid))
                    continue
                if verdict == "unknown":
                    # The second query could not answer (no row, purged record,
                    # absent or timed-out sacct). Inclusion is the safe
                    # direction for a refusal set; see the docstring.
                    found.append((f"comment:{comment}", jid))
                    held_unconfirmed += 1
                # verdict == "dead" — corroborated gone; omit.
        # Empirical-tripwire stderr line — only when sacct returned data, to
        # avoid noise on fresh clusters with no recent user jobs. The line is
        # what confirms or refutes the comment-format assumption the docstring
        # names: a persistent "0 prefix-matched" means the assumption drifted.
        # The two in-flight components are reported separately because they
        # mean different things: "confirmed live" is a job squeue or sacct saw
        # running, while "held on an unconfirmable second query" is the D1
        # over-block — a persistent non-zero held count says every delete on
        # this tree will refuse until the operator passes override_in_flight.
        if rows_scanned > 0:
            print(
                f"[reconcile] sacct-comment recovery: {rows_scanned} rows scanned, "
                f"{prefix_matched} prefix-matched, {len(found)} in-flight "
                f"({len(found) - held_unconfirmed} confirmed live, "
                f"{held_unconfirmed} held on an unconfirmable second query)",
                file=sys.stderr,
                flush=True,
            )
        return found

    def _pre_snakemake_invocation_guards(
        self,
        snakefile_path: Path,
        dry_run: bool,
        verbose: bool,
        working_dir: Path | None = None,
        skip_lock_check: bool = False,
    ) -> None:
        """Shared pre-Snakemake-invocation guard sequence.

        Threaded into every submit-path call site (local, single-job, tmux)
        so the at-most-once reconciliation runs on every SLURM-submitting
        code path and the dry-run skip stays uniform across all three modes.
        Order matters: the lock check runs first (its prompt is the
        highest-friction interactive step and a stale lock would defeat any
        downstream reconciliation), then the reconciliation runs only when
        ``dry_run`` is False (a dry run plans without submitting, so an
        in-flight duplicate does not yet matter).

        Parameters
        ----------
        snakefile_path : Path
            Path to the Snakefile (passed to the lock check for --unlock).
        dry_run : bool
            If True, skip the lock check and reconciliation entirely.
        verbose : bool
            If True, print status messages from the lock check.
        working_dir : Path | None, default None
            Snakemake working directory whose ``.snakemake/locks/`` subtree
            should be cleared by the lock check. When ``None`` (the
            run/submit default), the lock check falls through to
            ``self.analysis_paths.analysis_dir`` — the existing behavior on
            every run/submit caller, unchanged. The reprocess path shares the
            main ``analysis_dir/.snakemake/`` and passes ``skip_lock_check=True``
            instead (the lock check is bypassed for reprocess). The
            reconciliation guard is unaffected by ``working_dir`` — it sweeps
            the analysis-level ``_status/_submitted/`` sentinel directory which
            is shared across run and reprocess paths.
        skip_lock_check : bool, default False
            Threaded into :meth:`_check_and_clear_snakemake_lock`. When True
            (reprocess path only), the lock check returns before its
            interactive ``input()`` prompt — the ``_status/_orchestrator/``
            liveness gate is the reprocess concurrency authority. The run/submit
            path passes False (the default), so its behavior is byte-identical.
        """
        self._disclose_realised_retry_ceiling()
        self._check_and_clear_snakemake_lock(
            snakefile_path,
            dry_run=dry_run,
            verbose=verbose,
            working_dir=working_dir,
            skip_lock_check=skip_lock_check,
        )
        if not dry_run:
            # Reconciling here (return discarded) preserves reclaim+detect on
            # every guard call site — including the reprocess path and the
            # single-job/tmux submit methods that do NOT thread an alive-set
            # into Snakefile build. The Snakefile-build callers
            # (generate_snakefile_content / generate_master_snakefile_content)
            # additionally call _reconcile_inflight_submissions to CAPTURE the
            # alive set for wait-rule emission. The double call is idempotent:
            # reconcile only reclaims completed/failed markers and returns a
            # stable alive set.
            self._reconcile_inflight_submissions()
        # Provenance: the executor/jobstep versions this submission runs under. The GPU
        # inner-srun form (SLURM Ticket 24862 workaround) was validated against 2.1.0/0.4.0.
        try:
            from importlib.metadata import version as _pkg_version

            print(
                "[Workflow] snakemake-executor-plugin-slurm="
                f"{_pkg_version('snakemake-executor-plugin-slurm')} "
                f"jobstep={_pkg_version('snakemake-executor-plugin-slurm-jobstep')}",
                flush=True,
            )
        except Exception as _exc:  # never block a submit on a metadata read
            print(f"[Workflow] executor plugin versions unavailable: {_exc}", flush=True)

    def _report_config_args(self) -> str:
        """The ``--report-config`` flag for a rule that renders the report or a plot, or ``""``.

        ``analysis.run(report_config=...)`` chooses the rules to emit from that config, but the
        render and plot rules each build an analysis from ``cfg_analysis.yaml`` in their own
        process. When the analysis holds a run-entry config, this writes the config as the YAML
        that ``yaml_to_model`` reads back, beside the Snakefile, and returns the flag that points
        the rule at that file. The file is named by its content
        (``report_config_run_entry.{12 hex digits of its sha256}.yaml``) and written only when
        that name does not exist, so a run with a different config writes a different file and a
        workflow in flight keeps reading its own. Nothing deletes one: a file is read only through
        the flag of a Snakefile that names that file.

        Returns ``""`` with no run-entry config, so a run without ``report_config=`` emits the
        same Snakefile as before and writes no file. A re-process renders with the analysis
        config's settings: both re-process entries reset the attribute this reads to None.
        """
        cfg = getattr(self.analysis, "_run_entry_report_cfg", None)
        if cfg is None:
            return ""
        import hashlib
        import os
        import uuid

        text = yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        base = Path(RUN_ENTRY_REPORT_CONFIG_FILE)
        path = self.analysis_paths.analysis_dir / f"{base.stem}.{digest}{base.suffix}"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
            try:
                tmp.write_text(text)
                if path.exists():
                    # Another writer put the same content here first: skip the move.
                    tmp.unlink(missing_ok=True)  # EXEMPT-DU: transient-intermediate
                else:
                    tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)  # EXEMPT-DU: transient-intermediate
        return f" \\\n            --report-config {path}"

    def _get_config_args(
        self,
        analysis_config_yaml: Path | None = None,
        system_config_yaml: Path | None = None,
        hpc_system_config_yaml: Path | None = None,
        target_partition: str | None = None,
    ) -> str:
        """
        Generate common config path arguments.

        Parameters
        ----------
        analysis_config_yaml : Path | None
            If provided, use this analysis config instead of self.analysis.analysis_config_yaml
        system_config_yaml : Path | None
            If provided, use this system config instead of self.system.system_config_yaml.
            Threaded by SensitivityAnalysisWorkflowBuilder so each member rule
            invokes its runner script with the correct per-member system config.
        hpc_system_config_yaml : Path | None
            If provided, use this HPC-system config instead of
            self.analysis.hpc_system_config_yaml. Emitted as ``--hpc-system-config``
            only when an HPC config is present (the analysis attribute is None when
            no ``hpc_system_config.yaml`` was supplied) — so the emitted string is
            byte-identical to today when the third config is absent.
        target_partition : str | None
            The partition whose PartitionSpec GPU hardware/backend the
            GPU-compile runners (setup_workflow, run_simulation_runner) resolve +
            inject into ``TRITONSWMM_system``. Emitted as ``--target-partition`` ONLY
            when provided — the shared/non-GPU-compile rule emissions pass None and
            stay byte-identical. The GPU-compile target is the ENSEMBLE (sim)
            partition for BOTH the setup rule (whose native-mode build assertion reads
            the GPU build for that partition) and the sim rule (which runs it), NOT the
            processing
            partition (which is CPU post-processing and carries no GPU hardware).

        Returns
        -------
        str
            Config arguments string
        """
        analysis_cfg = analysis_config_yaml or self.analysis.analysis_config_yaml
        system_cfg = system_config_yaml or self.system.system_config_yaml
        hpc_cfg = hpc_system_config_yaml or self.analysis.hpc_system_config_yaml
        base = f"--system-config {system_cfg} \\\n            --analysis-config {analysis_cfg}"
        if hpc_cfg is not None:
            base += f" \\\n            --hpc-system-config {hpc_cfg}"
        if target_partition is not None:
            base += f" \\\n            --target-partition {target_partition}"
        return base

    def _delete_flags_for_force_rerun(
        self,
        spec: ResolvedForceRerunSpec,
        *,
        dry_run: bool = False,
        override_clear_raw: ClearRawValue | None = None,
        for_reprocess: bool = False,
    ) -> None:
        """Pre-delete `_status/*.flag` markers so Snakemake's MTIME trigger
        re-fires the dependent rules on the next workflow invocation.

        Snakemake's DAG
        re-planning cascades downstream invalidation automatically once an
        upstream input flag is deleted — the helper itself only deletes the
        directly-matched flags + their `.flag.json` sidecars.

        Glob anchors use delimiter-anchored separators matching the flag names the
        builders emit — ``*member-{v}_*.flag`` (non-terminal) AND
        ``*member-{v}.flag`` (terminal). Substring-only ``*member-{v}*.flag`` is
        NOT used because it false-matches `member-1` against `member-10`, `member-11`,
        `member-100`.

        Parameters
        ----------
        spec : ResolvedForceRerunSpec
            Pre-resolved (scope, tokens) target set. ``scope == "none"``
            short-circuits with no filesystem touch.
        override_clear_raw : ClearRawValue | None
            The clear-raw value the Snakefile this caller is about to write is generated
            under, passed through to ``utils.report_rule_figure_stems`` so the render
            floor deletes exactly the ``plots/eda/`` figures that Snakefile has rules for.
            ``None`` lets the stems read the production record, then the config.
        for_reprocess : bool
            True when the Snakefile about to run is ``Snakefile.reprocess``, whose
            generator reads the config's clear-raw alone; the override and the record are
            then ignored.
        """
        if spec.scope == "none":
            return
        status_dir = self.analysis_paths.analysis_dir / "_status"
        if not status_dir.exists():
            return

        # FLOOR -> flag-family prefixes. The floor stage and everything downstream are
        # invalidated; Snakemake's DAG re-planning then cascades the rest, exactly as this
        # method has always relied on. Selecting from this table is what keeps the delete
        # bounded: a floor at `render` must never reach `d_process_*`, because with
        # clear_raw in play re-running process can destroy raw BIN rasters.
        _FLOOR_FLAG_PREFIXES: dict[str, tuple[str, ...]] = {
            "simulate": ("c_run_", "d_process_", "e_consolidate_", "f_consolidate_experiment"),
            "process": ("d_process_", "e_consolidate_", "f_consolidate_experiment"),
            "consolidate": ("e_consolidate_", "f_consolidate_experiment"),
            "render": (),  # no completion flag exists for the plot/export/render family
        }
        # Direct attribute read, NOT getattr-with-default: the default could never fail on a
        # dataclass lacking the field, so it silently floored every force at "simulate" and
        # made the `render` branch below unreachable. An omission must now raise.
        stage = spec.stage
        if stage not in _FLOOR_FLAG_PREFIXES:
            raise ValueError(f"Unrecognized force-rerun stage: {stage!r}")
        prefixes = _FLOOR_FLAG_PREFIXES[stage]

        def _subject_matches(name: str) -> bool:
            """True when a flag belongs to the requested subject.

            Delimiter-anchored to the emitted flag names -- ``member-{v}_``
            (non-terminal) and ``member-{v}.flag`` (terminal). Substring-only matching is NOT
            used: it false-matches `member-1` against `member-10`, `member-11`, `member-100`.
            """
            if spec.scope == "all":
                return True
            tag = "member-" if spec.scope == "member" else "evt-"
            return any(f"{tag}{v}_" in name or name.endswith(f"{tag}{v}.flag") for v in spec.tokens)

        # NEVER a bare glob over _status/: the family is selected from the floor table and
        # the subject filter is applied on top. `scope == "all"` widens the SUBJECT, not the
        # STAGE -- it must not resurrect the pre-floor behaviour of deleting every flag.
        if spec.scope not in ("all", "member", "event"):
            raise ValueError(f"Unrecognized spec.scope: {spec.scope!r}")

        def _model_matches(name: str) -> bool:
            """True when a flag belongs to one of the requested MODEL arms.

            The model segment is READ by `constants.model_type_from_flag_name`, the inverse
            of the builders that MINT flag names — the one place the flag-name grammar is
            parsed, and it covers BOTH shapes (plain `c_run_{m}_evt-…` and sensitivity
            `c_run_{m}_member-{id}_evt-…`). This predicate used to split on `_evt-` itself
            and read `tritonswmm_member-0` as the model of every member-shaped flag, so no
            sensitivity member's `c_run_`/`d_process_` flag was ever deletable by a force.
            Anchoring on the model SEGMENT (never a substring test) is what keeps `swmm`
            from matching inside `tritonswmm` — the same class as the `member-1`/`member-10`
            trap `_subject_matches` above documents.

            FAIL-OPEN on a name carrying no model segment (`a_setup_complete`,
            `b_prepare_evt-...`): those are already excluded by the floor's prefix tuple
            before this runs, and returning False here would silently stop deleting them
            if a future floor ever included such a prefix. The prefix tuple is the thing
            that bounds the delete set; this axis narrows within it.

            A model-bearing name that does not fit the grammar makes the inverse raise, so a
            malformed `c_run_`/`d_process_` file under `_status/` aborts the whole force at
            submit time, loudly, rather than being silently skipped or deleted.
            """
            _model = model_type_from_flag_name(name)
            return _model is None or _model in spec.models

        matched_flags: set[Path] = {
            p
            for p in status_dir.glob("*.flag")
            if p.name.startswith(prefixes) and _subject_matches(p.name) and _model_matches(p.name)
        }

        for flag_path in sorted(matched_flags):
            logger.info("force_rerun[stage=%s]: deleting flag %s", stage, flag_path)
            # EXEMPT-DU: status-flag
            flag_path.unlink(missing_ok=True)
            sidecar = flag_path.with_suffix(flag_path.suffix + ".json")
            # EXEMPT-DU: status-flag
            sidecar.unlink(missing_ok=True)

        # The `render` floor has no completion flag to delete, so the CALLER must invalidate
        # what the plot/export/render rules read -- the reprocess_snakefile_generator
        # module docstring says exactly that ("Snakemake's mtime trigger re-fires only what the caller
        # invalidated"), and today no caller does. That is why a Snakefile regeneration at
        # 2026-08-05 17:19 left 28 figures from 2026-08-04 13:59 untouched.
        #
        # SUBJECT-BLIND, DELIBERATELY -- not an accident of a filter that fails to match.
        # `plots/` holds CROSS-SUB figures (plots/eda/raw_byte_identity, config_diff_maps,
        # eda_cross_hardware_magnitude) whose inputs span every member and which carry
        # NO subject token in their names or paths. A subject-scoped delete would refresh the
        # named member_ids' per-sim panels and leave those aggregates on disk built from pre-rerun
        # data -- a bundle internally inconsistent with its own inputs. A subject-scoped
        # render is rejected at config-load; see ForceRerunSpec._reject_subject_scoped_render.
        #
        # The figure AND its .manifest.json sidecar go together: the sidecar is what the
        # bundle harvest reads, so a figure removed without it leaves a dangling declaration.
        # `and not dry_run`: a dry run previews the DAG and must not destroy the deliverable
        # it is previewing. This block is the ONLY member of the force-rerun pre-delete family
        # that removes rendered CONTENT rather than a zero-byte trigger, and unlike the flag
        # and report-artifact deletions a dry run is allowed to make, nothing on a dry-run
        # path regenerates it -- a measured serial report render is 63 minutes. Its preview
        # yield is also zero: at a render floor `_FLOOR_FLAG_PREFIXES["render"]` is empty, so
        # deleting the figures would only reveal "every plot rule re-fires", which restates the
        # floor the caller just requested. Measured 2026-08-24: a `report --force-render
        # --dry-run` took four masters from 70/40/70/40 figures to 2 each, the survivors being
        # exactly the `plots/eda/` family this block exempts. Keyword-only with a False default,
        # so every existing caller is byte-identical.
        if stage == "render" and not dry_run:
            # The eda exemption is no longer spelled here. It reaches this site through
            # utils.select_regenerable_figures, which reads the one registry in
            # constants.UNREGENERABLE_ANALYSIS_SUBTREES -- so the inline subdirectory test
            # and its local import are gone rather than kept as a second copy of one rule.
            # The exemption covers only the plots/eda/ figures no active report rule
            # writes: those come from analysis.eda(), a non-Snakemake in-process facade, so
            # nothing rebuilds them after deletion and deleting them here would remove them
            # permanently and silently. A plots/eda/ figure the active reporting set's rules
            # write is named in report_rule_stems and deleted, because its rule rebuilds it.
            from hhemt.utils import report_rule_figure_stems

            _render_targets = select_regenerable_figures(
                self.analysis_paths.analysis_dir,
                self.analysis_paths.analysis_dir / "plots",
                on_select=lambda p: logger.info("force_rerun[stage=render]: deleting figure %s", p),
                report_rule_stems=report_rule_figure_stems(
                    self.analysis, override_clear_raw=override_clear_raw, for_reprocess=for_reprocess
                ),
            )
            # ONE accounting call for every figure + sidecar; delete_and_account does the
            # O(1) DU-sentinel decrement for them.
            from hhemt.du_sentinels import delete_and_account

            delete_and_account(_render_targets, scope_dir=self.analysis_paths.analysis_dir, scope="analysis")

    def _cpu_sim_partition(self, cfg_analysis=None) -> str | None:
        """Resolve the SLURM partition for CPU-ONLY simulation rules (``run_swmm``).

        A CPU-only sim emits no ``--gres``, so submitting it to a GPU partition whose
        QOS enforces a GRES minimum is rejected BEFORE it runs: on UVA Rivanna the
        emitted ``-A {your-allocation} -p gpu -t 90 --mem 2000 --nodes=1 --ntasks=1
        --cpus-per-task=1`` returned ``sbatch: error: QOSMinGRES`` / ``Job violates
        accounting/QOS policy`` and left a 0-byte ``swmm_evt-*.log``.

        Every OTHER CPU-only rule (setup / prepare / process / consolidate) already
        routes to ``hpc_setup_and_analysis_processing_partition``; the CPU-only SIM
        rung was the sole rule inheriting the GPU ensemble partition. Resolution order:
        the explicit selector, then the CPU processing partition, then the ensemble
        partition as a last resort (which preserves the historical value when a config
        sets neither, and is a provable no-op on clusters where both selectors name the
        same partition, e.g. Frontier ``batch``).

        A token ``--gres=gpu:1`` on the GPU partition is deliberately NOT used: it holds
        a GPU idle for a serial run and trips UVA Research Computing's 0%-GPU-utilization
        auto-cancel, trading a fail-fast submit rejection for a
        mid-run kill.
        """
        cfg = cfg_analysis if cfg_analysis is not None else self.cfg_analysis
        return (
            cfg.hpc_cpu_sim_partition or cfg.hpc_setup_and_analysis_processing_partition or cfg.hpc_ensemble_partition
        )

    def _build_resource_block(
        self,
        partition: str | None,
        runtime_min: int,
        mem_mb: int,
        nodes: int,
        tasks: int,
        cpus_per_task: int,
        gpus_total: int = 0,
        gpus_per_node_config: int = 0,
        gpu_hardware: str | None = None,
        gpu_alloc_mode: Literal["gres", "gpus"] = "gres",
        mpi: bool = False,
    ) -> str:
        """
        Build a Snakemake resources block.

        Parameters
        ----------
        partition : str | None
            SLURM partition name. Required outside local mode (None raises ValueError);
            in local mode a None is interpolated as the literal "None".
        runtime_min : int
            Runtime limit in minutes
        mem_mb : int
            Memory in MB
        nodes : int
            Number of nodes
        tasks : int
            Number of MPI tasks
        cpus_per_task : int
            CPUs per task (OpenMP threads)
        gpus_total : int
            Total GPUs per job (0 if no GPUs)
        gpus_per_node_config : int
            GPUs per node configured for the cluster (0 if no GPUs)
        gpu_hardware : str | None
            GPU model name for SLURM gres/gpus specification
        gpu_alloc_mode : Literal["gres", "gpus"]
            Which SLURM GPU directive to emit in resources
        mpi : bool
            If True, adds mpi=True to resources (required for SLURM executor to set --ntasks > 1)

        Returns
        -------
        str
            Formatted resources block
        """
        if partition is None and (self.cfg_analysis.multi_sim_run_method != "local"):
            raise ValueError("hpc partition must be set when generating SLURM resources")
        partition_name = partition
        if gpus_total > 0 and gpus_per_node_config < 1:
            raise ValueError("hpc_gpus_per_node must be set when requesting GPUs")

        nodes_from_gpu = self._calculate_nodes_for_gpus(gpus_total, gpus_per_node_config)
        sim_nodes = max(nodes, nodes_from_gpu)
        gpus_per_node = math.ceil(gpus_total / sim_nodes) if gpus_total > 0 else 0

        block = f"""        slurm_partition=\"{partition_name}\",
        runtime={runtime_min},"""

        # GPU-job task emission, branched on the duplication hazard.
        #
        # gres-mode multi-GPU (UVA, gpus_total>=2): the snakemake-executor-plugin-
        # slurm jobstep runs the rule command via `srun -n1` (anti-dup), but a
        # parent sbatch carrying --ntasks-per-gpu=1 exports SLURM_NTASKS_PER_GPU=1,
        # which that inner `srun -n1` inherits and SLURM re-expands to N tasks
        # (_handle_ntasks_per_tres_step) -> N duplicate run_simulation_runner copies
        # race on shared _status/hotstart/output. The fix routes this case through
        # the executor's `mpi` + `tasks` path instead: tasks_per_gpu=0 SUPPRESSES
        # --ntasks-per-gpu (submit_string.py:90 `if ntasks_per_gpu >= 1`, issue #316);
        # mpi=True + tasks=N emits a bare --ntasks=N (submit_string.py:97-121) and
        # flips the jobstep to its no-srun branch (jobstep __init__.py:97 — command
        # runs ONCE). set_gres_string still emits --gres=gpu:hw:N. Net sbatch:
        # `--gres=gpu:hw:N --ntasks=N` with NO --ntasks-per-gpu poison var. Per-rank
        # GPU binding is re-established by run_simulation.py's inner gres srun. Since
        # 19ef9fa4 that srun is `--ntasks=N --gpus-per-task=1` (tres_bind per_task:1)
        # with NO --overlap (SLURM Ticket 24862, 2026-09-21) and the hhemt.gpu_bind_guard
        # wrapper; the older `--ntasks-per-gpu=1 -> single:1` form survives only
        # on the single-GPU / 1_job_many_srun_tasks branch.
        #
        # Single-GPU gres (gpus_total==1), Frontier gpus-mode, and CPU jobs are
        # IMMUNE and keep their existing emission byte-identically.
        gres_multi_gpu = gpus_total >= 2 and gpu_alloc_mode == "gres"
        # --exclusive (whole-node hold) is correct ONLY when the sim wants every GPU
        # on the node. For a strict subset (2 <= n_gpus < gpus_per_node) we allocate
        # exactly n_gpus GPUs + cpus_per_task=1 (no carve). NOTE (2026-09-21): the
        # partial-node grant does NOT by itself guarantee N bound GPUs -- the earlier PASSes
        # measured placements (SLURM Ticket 24862 makes an --overlap step short on a
        # mixed-locality grant; member 40 ran 4 ranks on 2 GPUs). Binding is now
        # guaranteed by the inner srun (no --overlap) + hhemt.gpu_bind_guard, not by
        # this grant. gpus_total >= gpus_per_node_config also covers multi-node
        # full-GPU sims (e.g. n_gpus=16 on 8-GPU nodes).
        full_node_gpu = gres_multi_gpu and gpus_per_node_config >= 1 and gpus_total >= gpus_per_node_config

        # For GPU jobs: set tasks=1 (1 task per GPU, SLURM executor uses --ntasks-per-gpu)
        # For non-GPU jobs: set tasks=<actual MPI rank count>
        if gres_multi_gpu:
            block += f"\n        tasks={gpus_total},"  # one task per requested GPU
        elif gpus_total > 0:
            block += "\n        tasks=1,"  # 1:1 GPU-to-task mapping
        else:
            block += f"\n        tasks={tasks},"  # Use actual task count

        block += f"""
        cpus_per_task={cpus_per_task},
        mem_mb={mem_mb},
        nodes={sim_nodes}"""

        # Emit mpi=True for non-GPU MPI jobs AND for gres-mode multi-GPU jobs.
        # For gres-multi-GPU it drives the executor's --ntasks=N path (see block
        # comment above); for non-GPU MPI it has its historical meaning. Frontier
        # gpus-mode and single-GPU gres never set it.
        if (mpi and gpus_total == 0) or gres_multi_gpu:
            block += ",\n        mpi=True"

        if gres_multi_gpu:
            # tasks_per_gpu=0 suppresses --ntasks-per-gpu in the executor's gpu_job
            # branch so the mpi/--ntasks path is the sole task-count driver.
            block += ",\n        tasks_per_gpu=0"
            # --exclusive (whole-node hold) is emitted ONLY for a full-node GPU sim
            # (n_gpus >= gpus_per_node — single full node or multi-node full-GPU). It
            # upgrades the grant to whole-node so every GPU's gres.conf affinity cores
            # are held; without it the partial-node grant bound only N/2 of N GPUs
            # on a shared-affinity node (observed on 8-GPU a6000 nodes).
            # For a STRICT SUBSET (2 <= n_gpus < gpus_per_node) --exclusive is OMITTED,
            # because holding the whole node would strand the unused GPUs and trip UVA
            # Research Computing's 0%-GPU-utilization auto-cancel. A 2026-06-10
            # measurement of the partial-node grant (gres/gpu=N, cpus_per_task=1) on
            # a6000 and a100 checked GPU PLACEMENT on the allocation only. Not
            # established: that every rank's STEP binds a distinct GPU on a subset
            # grant -- a 2026-09-21 run allocated 4 GPUs and exposed 2 to the step.
            # On the batch_job gres branch, run_simulation.py checks per-step binding
            # at launch through hhemt.gpu_bind_guard; this resource block does not.
            # Do NOT carve cpus_per_task for subsets -- the per-GPU carve half-binds
            # a100. slurm_extra is the executor passthrough; the bare exclusive=True
            # resource key is NOT recognized.
            if full_node_gpu:
                block += ',\n        slurm_extra="--exclusive"'

        if gpus_total > 0:
            if gpu_alloc_mode == "gpus":
                block += f",\n        gpu={gpus_total}"
                if gpu_hardware:
                    block += f',\n        gpu_model="{gpu_hardware}"'
            else:
                if gpu_hardware:
                    block += f',\n        gres="gpu:{gpu_hardware}:{gpus_per_node}"'
                else:
                    block += f',\n        gres="gpu:{gpus_per_node}"'

        # ---- The global in-flight CPU weight. -----------------------
        # ABSENT-NOT-INFINITE: when max_concurrent_cpus is unset we append NOTHING,
        # so this block is byte-identical to a tree without the feature and both
        # Snakefile goldens are untouched. The name is namespaced so it can never
        # collide with an executor-read resource: submit_string.py reads only named
        # keys (runtime/constraint/qos/mem_mb/nodes/gres/tasks/tasks_per_gpu/mpi/
        # slurm_extra/...) with ZERO generic loops, and partitions.py:292 iterates a
        # FIXED 7-key limit dict, so `hhemt_cpus` reaches neither sbatch nor
        # partition eligibility.
        #
        # THE WEIGHT IS WHAT SLURM METERS, NEVER WHAT THE JOB REQUESTS. Under
        # `--exclusive` (the full-node GPU hold above) SLURM charges the WHOLE NODE
        # while tasks*cpus_per_task under-counts it -- MEASURED at 6x on job
        # 14452815 (ReqTRES cpu=16 vs AllocTRES cpu=96, a 2-node a6000 hold at
        # 48 CPU/node). A budget that under-counts permits breaching the ceiling
        # while reporting compliance, which is worse than no budget.
        #
        # TWO EMITTERS BYPASS THIS METHOD AND CARRY NO WEIGHT. NEITHER LEAKS:
        # _delete_rule_resources emits its own `resources:` line, but the delete
        # workflow runs from its OWN Snakefile.delete with its own driver and its
        # own global_resources -- a separate bag, not an unweighted hole in this
        # one. The wait_for_* block is a localrules: job that polls a sentinel and
        # holds no cluster CPU at all. Do not "fix" either by routing it through
        # here; that would put delete jobs into the sim bag.
        #
        # POSITION IS NOT LOAD-BEARING. The weight is appended last only because
        # every shape-determining local is settled by here; the tests parse it via
        # _hhemt_cpus_weight rather than assuming it is the final resource, so a
        # later resource appended after it does not break them.
        _budget = self.cfg_hpc_system.max_concurrent_cpus if self.cfg_hpc_system else None
        if _budget is not None:
            if full_node_gpu:
                # Full-node GPU hold: --exclusive holds every CPU on every allocated node.
                _cpn = self._resolve_cpus_per_node(partition)
                if _cpn is None:
                    # THE ONLY LEGITIMATE GENERATION-TIME RAISE. Every other emitted
                    # resource-block form is computable; this is not an unmodelled shape but a
                    # genuinely ABSENT operand. Refusing here is deliberate and the
                    # alternative was rejected: the conservative over-estimate for a
                    # full-node hold is the whole node, which silently converts a
                    # safety rail into a throttle the operator sees only as a slow
                    # campaign with no error.
                    raise ConfigurationError(
                        field="hpc_system_config.partitions.cpus_per_node",
                        message=(
                            f"max_concurrent_cpus is set, but partition {partition!r} is not "
                            f"declared in hpc_system_config.partitions, or declares no "
                            f"cpus_per_node. This rule takes the --exclusive full-node GPU path "
                            f"(gpus_total={gpus_total} >= gpus_per_node_config="
                            f"{gpus_per_node_config}), where SLURM meters every CPU on the node, "
                            f"so its weight cannot be computed. Declare cpus_per_node on that "
                            f"partition, or unset max_concurrent_cpus."
                        ),
                        config_path=None,
                    )
                _weight = sim_nodes * _cpn
            elif gres_multi_gpu:
                _weight = gpus_total * cpus_per_task  # gres multi-GPU: tasks == gpus_total
            elif gpus_total >= 1:
                # gpus-mode (Frontier) and single-GPU gres. tasks_per_gpu is emitted
                # ONLY on the gres_multi_gpu branch above, so it is None here and
                # submit_string.py:83-88 falls back to `tasks`, which is 1 -- giving
                # --ntasks-per-gpu=1 and deterministically gpus_total tasks.
                _weight = gpus_total * cpus_per_task
            else:
                _weight = tasks * cpus_per_task  # CPU rule
            block += f",\n        hhemt_cpus={_weight}"
        return block

    @staticmethod
    def _calculate_nodes_for_gpus(total_gpus: int, gpus_per_node: int) -> int:
        if total_gpus <= 0:
            return 1
        return max(1, math.ceil(total_gpus / gpus_per_node))

    def _get_report_cfg_static_backend(self) -> Literal["matplotlib", "plotly"]:
        # cfg_analysis.report is required by analysis_config
        # Pydantic schema; sourcing static_backend inline removes the need
        # for the legacy peer-file path resolution.
        return _shape_report_cfg(self.analysis).interactive.static_backend

    def _resolve_account(self) -> str | None:
        """SLURM account default-resource.

        Returns cfg_hpc_system.default_account when the per-HPC-system config is
        present; else None (the legacy cfg_analysis.hpc_account is
        retired — a LOCAL analysis has no account and emits none, byte-identical
        to the prior null read).
        """
        if self.cfg_hpc_system is not None:
            return self.cfg_hpc_system.default_account
        return None

    def _resolve_gpu_alloc_mode(self) -> Literal["gres", "gpus"]:
        """Gres-vs-gpus GPU allocation channel.

        Prefer cfg_hpc_system.gpu_allocation_flavor; default to "gpus" when no
        flavor is declared (the legacy
        cfg_system.preferred_slurm_option_for_allocating_gpus is retired; the
        "gpus" default preserves the legacy ``or "gpus"`` behavior).
        """
        if self.cfg_hpc_system is not None and self.cfg_hpc_system.gpu_allocation_flavor is not None:
            return self.cfg_hpc_system.gpu_allocation_flavor
        # The legacy cfg_system.preferred_slurm_option_for_allocating_gpus is
        # retired; default to "gpus" when no flavor is declared (byte-identical to
        # the legacy ``or "gpus"`` default).
        return "gpus"

    def _resolve_gpus_per_node(self, partition_name: str | None) -> int:
        """Per-node GPU topology for the given (sim) partition.

        Prefer the PartitionSpec.gpus_per_node of the named partition when
        cfg_hpc_system is present AND the partition is declared AND it carries a
        gpus_per_node value; else 0 (the legacy
        cfg_analysis.hpc_gpus_per_node is retired; 0 == no GPU topology per the
        _build_resource_block contract).
        """
        if self.cfg_hpc_system is not None and partition_name is not None:
            spec = self.cfg_hpc_system.partitions.get(partition_name)
            if spec is not None and spec.gpus_per_node is not None:
                return spec.gpus_per_node
        return 0

    def _resolve_cpus_per_node(self, partition_name: str | None) -> int | None:
        """Per-node CPU topology for the given partition.

        Read by _build_resource_block's in-flight CPU weight for a full-node GPU hold.

        Prefer the PartitionSpec.cpus_per_node of the named partition when
        cfg_hpc_system is present AND the partition is declared AND it carries a
        cpus_per_node value; else None (the legacy
        cfg_analysis.hpc_cpus_per_node is retired; the `not isinstance(..., int)`
        guard at the one-big-job dry-run preserves graceful-skip on None).
        """
        if self.cfg_hpc_system is not None and partition_name is not None:
            spec = self.cfg_hpc_system.partitions.get(partition_name)
            if spec is not None and spec.cpus_per_node is not None:
                return spec.cpus_per_node
        return None

    def _resolve_gpu_hardware(self, partition_name: str | None) -> str | None:
        """The GPU arch string for the given partition.

        Prefer the PartitionSpec.gpu_hardware of the named partition (gpu_hardware
        lives on the partition spec) when cfg_hpc_system is present
        AND the partition is declared AND it carries a gpu_hardware value; else
        None (the legacy cfg_system.gpu_hardware is retired). system.py reads the
        constructor-injected attribute instead; this builder helper
        resolves the per-partition value to inject + to emit in SLURM directives,
        for ``generate_snakefile_content`` and ``_generate_single_job_submission_script``.
        """
        if self.cfg_hpc_system is not None and partition_name is not None:
            spec = self.cfg_hpc_system.partitions.get(partition_name)
            if spec is not None and spec.gpu_hardware is not None:
                return spec.gpu_hardware
        # The legacy cfg_system.gpu_hardware is retired; None when the
        # partition declares no GPU hardware / no hpc_system_config is present.
        return None

    def _resolve_additional_modules(self) -> str | None:
        """The `module load` argument string.

        Prefer cfg_hpc_system.additional_modules (a ``list[str]``) joined on a
        single space into the ``str`` the `module load {modules}` emitters expect
        (module names are space-free, so the join is lossless). Returns None when
        no modules are configured so the existing ``if modules:`` guards stay
        byte-identical.
        """
        # The single join site is the config.hpc_system free function
        # (also used by the GPU-compile runners, which have no builder instance);
        # the legacy cfg_system fallback is retired.
        return resolve_additional_modules(self.cfg_hpc_system)

    def _make_rule_emission_context(self, *, static_backend: Literal["matplotlib", "plotly"]) -> RuleEmissionContext:
        """Build the shared per-Snakefile-emission context the new
        module-level rule helpers (_emit_plot_rule, _emit_render_report_rule,
        _emit_rule_all) consume. All renderer + runner rules read
        their report cfg inline from cfg_analysis.report, so a single
        config-args string suffices.
        """
        log_dir_rel = str(self.analysis_paths.analysis_log_directory.relative_to(self.analysis_paths.analysis_dir))
        # Report-tail plot rules submit to the CPU processing partition under
        # `--executor slurm` (matching render_report/setup/process/consolidate).
        # Empty in `local` mode so the emitted Snakefile is byte-identical there
        # and no literal "None" partition leaks.
        # Emit the CPU processing partition when the report-tail
        # plot rules will run under `--executor slurm`. That is true for the
        # NATIVE dispatch families (multi_sim_run_method != "local", e.g.
        # 1_job_many_srun_tasks / batch_job — the pre-fix clause, unchanged) AND
        # for a `local` dispatch-family run whose RESOLVED execution locus is
        # slurm (the doi_emitter emit path: multi_sim_run_method="local" +
        # execution_mode="slurm"). Without the partition, the CPU plot rungs
        # inherit default-resources' GPU ensemble partition and are QOS-rejected
        # (QOSMinGRES, master-log-confirmed). A genuine local `--cores` run
        # (locus None/"local") still emits "" — byte-identical to the pre-fix
        # form (this is why the committed byte-identity goldens, captured from a
        # DIRECT generate_* call where the field stays None, need no regen).
        _runs_under_slurm = (
            self.cfg_analysis.multi_sim_run_method != "local" or self._resolved_execution_locus == "slurm"
        )
        _report_tail_partition = (
            str(self.cfg_analysis.hpc_setup_and_analysis_processing_partition or "") if _runs_under_slurm else ""
        )
        # Local import: keeps workflow.py's module-level import set unchanged and matches
        # this file's existing habit of importing report_renderers symbols locally.
        from hhemt.report_renderers._model_arms import arm_label as _arm_label
        from hhemt.run_plan import run_plan

        return RuleEmissionContext(
            python_executable=self.python_executable,
            log_dir_rel=log_dir_rel,
            conda_env_path=str(self._get_conda_env_path()),
            config_args_str=self._get_config_args() + self._report_config_args(),
            is_sensitivity=bool(getattr(self.cfg_analysis, "toggle_sensitivity_analysis", False)),
            static_backend=static_backend,
            report_tail_slurm_partition=_report_tail_partition,
            model_arm=_arm_label(list(run_plan(self.analysis).adapter_keys)),
        )

    def _build_plot_rule_block_system_overview(
        self,
        input_flag: str = "_status/e_consolidate_complete.flag",
        *,
        ctx: RuleEmissionContext | None = None,
    ) -> str:
        """Generate the Snakemake rule for the 2-panel system-overview plot.

        Left panel is the SWMM model elements view; right panel is the
        DEM elevation raster.

        ``input_flag`` defaults to the regular multisim consolidation flag
        (`e_consolidate_complete`); the sensitivity master Snakefile passes
        `f_consolidate_experiment_complete.flag` instead.
        """
        if ctx is None:
            ctx = self._make_rule_emission_context(static_backend=self._get_report_cfg_static_backend())

        spec = RuleSpec(
            rule_name="plot_system_overview",
            renderer_module="system_overview",
            input_flags=(input_flag,),
            output_path_template="plots/system_overview__OUTPUT_EXT__",
            source_paths=(),
            sources_from_manifest=True,
            wildcards=(),
            extra_cli_flags=(),
            extra_params=(),
            report_kwargs={
                "caption": "report/captions/system_map.rst",
                "category": "System Information",
                "labels": '{"figure": "System map"}',
            },
            resources_yaml="mem_mb=2000, time_min=10",
            log_path_template="logs/plots/system_overview.log",
        )
        return _emit_plot_rule(spec, ctx)

    def _build_plot_rule_block_disk_utilization(
        self,
        input_flag: str = "_status/e_consolidate_complete.flag",
        *,
        ctx: RuleEmissionContext | None = None,
    ) -> str:
        """Emit the Snakemake rule for the Disk Utilization sidebar card.

        Reads the analysis-level `_status/_du.json` written by the
        analysis-scope consolidate path; renders a compact HTML table.
        """
        if ctx is None:
            ctx = self._make_rule_emission_context(static_backend=self._get_report_cfg_static_backend())

        spec = RuleSpec(
            rule_name="plot_disk_utilization",
            renderer_module="disk_utilization",
            input_flags=(input_flag,),
            output_path_template="plots/disk_utilization__OUTPUT_EXT__",
            source_paths=(),
            sources_from_manifest=True,
            wildcards=(),
            extra_cli_flags=(),
            extra_params=(),
            report_kwargs={
                "caption": "report/captions/disk_utilization.rst",
                "category": "System Information",
                "labels": '{"figure": "Disk Utilization"}',
            },
            resources_yaml="mem_mb=1000, time_min=5",
            log_path_template="logs/plots/disk_utilization.log",
        )
        return _emit_plot_rule(spec, ctx)

    def _build_plot_rule_block_metadata(
        self,
        input_flag: str = "_status/e_consolidate_complete.flag",
        *,
        ctx: RuleEmissionContext | None = None,
    ) -> str:
        """Emit the Snakemake rule for the Metadata report page.

        Projects the `ro-crate-metadata.json` provenance sidecar written at
        consolidation, the reprex reproduction guide (pure config-schema
        introspection), and the SLURM efficiency report into one static HTML page.

        `report_kwargs["category"]` MUST equal `_TMPL_METADATA`'s
        (`"Metadata"`) — the co-sourcing guard checks exactly this.
        """
        if ctx is None:
            ctx = self._make_rule_emission_context(static_backend=self._get_report_cfg_static_backend())

        spec = RuleSpec(
            rule_name="plot_metadata",
            renderer_module="metadata",
            input_flags=(input_flag,),
            output_path_template="plots/metadata__OUTPUT_EXT__",
            source_paths=(),
            sources_from_manifest=True,
            wildcards=(),
            extra_cli_flags=(),
            extra_params=(),
            report_kwargs={
                "caption": "report/captions/metadata.rst",
                "category": "Metadata",
                "labels": '{"figure": "Metadata"}',
            },
            resources_yaml="mem_mb=1000, time_min=5",
            log_path_template="logs/plots/metadata.log",
            # Declared so a re-fire of export_scenario_status (stamp content changed)
            # reaches this page: it reads both products, and an undeclared read gives
            # Snakemake no edge to schedule the re-render along.
            additional_inputs=("scenario_status.csv", "validation_report.json"),
        )
        return _emit_plot_rule(spec, ctx)

    def _build_plot_rule_block_workflow_performance(
        self,
        input_flag: str = "_status/e_consolidate_complete.flag",
        *,
        ctx: RuleEmissionContext | None = None,
    ) -> str:
        """Emit the Snakemake rule for the Workflow Performance page.

        The whole-experiment run timeline (projected from the per-rule
        `_status/*.flag.json` sidecars) and the SLURM resource-efficiency table, both
        extracted out of the Metadata page because they describe how the workflow RAN
        rather than what it produced.

        `report_kwargs["category"]` MUST equal `_TMPL_WORKFLOW_PERFORMANCE`'s
        (`"Workflow Performance"`) — the co-sourcing guard checks exactly this.

        NOTE the `source_paths` here is the RULE-emission declaration used to render the
        caption's Sources block; it is deliberately EMPTY because this page's real source
        set is discovered at render time (a glob over `_status/` and over the efficiency
        report directory) and is legitimately empty on a fresh analysis. The renderer's
        own `emit_plot_with_sources` call is what declares the actual reads.
        """
        if ctx is None:
            ctx = self._make_rule_emission_context(static_backend=self._get_report_cfg_static_backend())

        spec = RuleSpec(
            rule_name="plot_workflow_performance",
            renderer_module="workflow_performance",
            input_flags=(input_flag,),
            output_path_template="plots/workflow_performance__OUTPUT_EXT__",
            source_paths=(),
            sources_from_manifest=True,
            wildcards=(),
            extra_cli_flags=(),
            extra_params=(),
            report_kwargs={
                "caption": "report/captions/workflow_performance.rst",
                "category": "Workflow Performance",
                "labels": '{"figure": "Workflow performance"}',
            },
            resources_yaml="mem_mb=1000, time_min=5",
            log_path_template="logs/plots/workflow_performance.log",
            # Declared for the same reason as plot_metadata's: this page reads the
            # status CSV, and only a declared input is re-rendered when the rule that
            # writes it re-fires.
            additional_inputs=("scenario_status.csv",),
        )
        return _emit_plot_rule(spec, ctx)

    def _build_process_rule_block(
        self,
        model_type: str,
        *,
        which_arg: str,
        config_args: str,
        log_dir_str: str,
        conda_env_path: str,
        process_resources: str,
        compression_level: int,
        override_clear_raw: ClearRawValue | None,
    ) -> str:
        """Emit a single ``rule process_{model_type}`` block.

        Extracted from ``generate_snakefile_content`` so the same template
        is reused by the reprocess generator
        (``reprocess_snakefile_generator.generate_reprocess_snakefile``).
        Clearing is driven by ``cfg_analysis.clear_raw`` + the
        ``--override-clear-raw`` runtime override (this method's
        ``override_clear_raw`` parameter); force-rerun is handled by
        ``--override-force-rerun`` via login-side flag pre-deletion.
        """
        override_clear_raw_arg = (
            f"--override-clear-raw '{json.dumps(override_clear_raw)}' " if override_clear_raw is not None else ""
        )
        return f'''
rule process_{model_type}:
    input: "_status/c_run_{model_type}_evt-{{event_id}}_complete.flag"
    output: "_status/d_process_{model_type}_evt-{{event_id}}_complete.flag"
    log: "{log_dir_str}/sims/process_{model_type}_evt-{{event_id}}.log"
    group: "process_evt_{{event_id}}"
    # A GROUP IS THE RETRY UNIT, AND IT INHERITS THE MAXIMUM retries: OF ITS MEMBERS.
    # Verified against the pinned snakemake 9.15.0: jobs.py:1786-1787 is
    # `return max(job.restart_times for job in self.jobs)`; jobs.py:1763-1769's
    # attempt setter propagates the incremented attempt to EVERY member; and
    # jobs.py:1518-1520's remove_existing_output iterates every member and deletes
    # its outputs at group start. So one member's failure re-runs the WHOLE group
    # from scratch, at the highest retry count any member declares, with no
    # skip-what-succeeded path.
    #
    # Inert today: the three process_* rules in this group all take the global
    # restart-times baseline, so the max() is that baseline. It stops being inert the
    # moment a rule carrying its own high `retries:` joins -- the sim rules emit
    # _resolved_simulate_retries(), deliberately raised for hotstart-resume sweeps.
    # Grouping a sim with its own process job was evaluated 2026-09-02 and REJECTED
    # for exactly this: a deterministic process failure would re-run a ~100-minute
    # simulation up to the SIM's retry count, across a 3,798-event ensemble.
    # DO NOT add a rule with its own `retries:` directive to this group.
    #
    # THIS REJECTION IS ABOUT SNAKEMAKE `group:` (GroupJob retry/output semantics) AND
    # NOTHING ELSE. A SINGLE COMBINED RULE that runs the sim runner and then the process
    # runner in one shell (analysis_config.process_in_sim_rule=True, 2026-09-12) is a
    # different mechanism: no member outputs are removed at group start and no attempt
    # counter propagates, and its safety under `retries:` rests on the SIM RUNNER's
    # own idempotence -- run_simulation.prepare_simulation_command returns None when
    # model_run_completed (the per-model log field), so a processing failure re-runs
    # only the processing pass, never the solver. Executed 2026-09-12 on a completed
    # synth scenario. Do not read the paragraph above as forbidding that rule.
    priority: 100
    conda: "{conda_env_path}"
    params:
        event_iloc=lambda wildcards: ILOC_BY_EVENT_ID[wildcards.event_id],
    resources:
{process_resources}
    shell:
        """
        {self._container_process_prefix}{self._process_python_executable} -m hhemt.process_timeseries_runner \\
            --event-iloc {{params.event_iloc}} \\
            {config_args} \\
            --model-type {model_type} \\
            --which {which_arg} \\
            {override_clear_raw_arg}\\
            --compression-level {compression_level} \\
            --flag-output {{output}} \\
            --rule-name process_{model_type} \\
            --event-id {{wildcards.event_id}} \\
            2>&1 | tee {{log}}
        """
'''

    def _build_consolidate_rule_block(
        self,
        *,
        consolidate_input_str: str,
        which: str,
        config_args: str,
        log_dir_str: str,
        conda_env_path: str,
        consolidate_resources: str,
        compression_level: int,
        allow_incomplete: bool = False,
    ) -> str:
        """Emit the ``rule consolidate`` block.

        Extracted from ``generate_snakefile_content`` so the same template
        is reused by the reprocess generator
        (``reprocess_snakefile_generator.generate_reprocess_snakefile``)
        which can supply a different ``consolidate_input_str`` (referencing
        existing ``c_run_*`` sim flags directly when reprocess starts at
        ``consolidate`` and the process stage is skipped).

        ``allow_incomplete`` (default False) opts into the consolidate runner's
        ``--allow-incomplete`` mode, which demotes the runner's
        ``all_sims_run`` hard fail to a warning so reprocess against a
        partially-complete analysis dir can proceed against the
        Snakefile-DAG-scoped subset of completed scenarios. The canonical
        workflow path (``generate_snakefile_content``) leaves this False so
        unexpected sim absence still fails fast.

        Force-rerun is handled by ``--override-force-rerun`` via login-side
        flag pre-deletion.
        """
        return f'''
rule consolidate:
    input: {consolidate_input_str}
    output: "_status/e_consolidate_complete.flag"
    log: "{log_dir_str}/consolidate.log"
    conda: "{conda_env_path}"
    resources:
{consolidate_resources}
    shell:
        """
        {self.python_executable} -m hhemt.consolidate_workflow \\
            {config_args} \\
            --compression-level {compression_level} \\
            {"--allow-incomplete " if allow_incomplete else ""}\\
            --which {which} \\
            --flag-output {{output}} \\
            --rule-name consolidate \\
            2>&1 | tee {{log}}
        """
'''

    def _consolidate_scenario_resources(self) -> str:
        """Resource block of rule ``consolidate_scenario``.

        With ``toggle_consolidate_timeseries`` off the rule fans in the process flags and writes one small DU sentinel,
        so it asks for one CPU, 2048 MB and 10 minutes. With it on the rule also writes its own event's region of every
        series group into the analysis store (``write_event_series``), and the resource request is read from
        ``hpc_runtime_min_for_scenario_consolidation`` and ``hpc_mem_allocation_for_scenario_consolidation_mb``; the
        gridded variables decode in a thread pool of up to four workers, so it asks for four CPUs. The CPU count is
        provisional until the run-close measurement at 2 and 4 CPUs (RC3).
        """
        cfg = self.cfg_analysis
        writes_series = bool(getattr(cfg, "toggle_consolidate_timeseries", False))
        return self._build_resource_block(
            partition=cfg.hpc_setup_and_analysis_processing_partition,
            runtime_min=cfg.hpc_runtime_min_for_scenario_consolidation if writes_series else 10,
            mem_mb=cfg.hpc_mem_allocation_for_scenario_consolidation_mb if writes_series else 2048,
            nodes=1,
            tasks=1,
            cpus_per_task=4 if writes_series else 1,
        )

    def _allocate_timeseries_resources(self) -> str:
        """Resource block of rule ``allocate_timeseries``: metadata writes and one template event's lazy slice."""
        return self._build_resource_block(
            partition=self.cfg_analysis.hpc_setup_and_analysis_processing_partition,
            runtime_min=30,
            mem_mb=8192,
            nodes=1,
            tasks=1,
            cpus_per_task=1,
        )

    def _build_allocate_timeseries_rule_block(
        self,
        *,
        enabled_models: list[str],
        config_args: str,
        log_dir_str: str,
        conda_env_path: str,
        allocate_resources: str,
        compression_level: int,
        flag_prefix: str = "d_process",
    ) -> str:
        """Emit ``rule allocate_timeseries``, which lays out the series groups of the analysis store once.

        The allocation needs the dimensions and fixed labels of ONE template event's source series stores (the first
        event of ``SIM_IDS``, passed to the runner as ``--event-iloc``), so the rule waits for that event's process
        flags only and every other event's processing overlaps the allocation and the consolidation of the events
        before it. The variables the layout holds do not come from the template: the allocation lays out every
        variable of the analysis configuration's configured set, so a variable only a later event carries has its array
        already (DR-13). The runner is also told every event the workflow runs (``--scheduled-ilocs``), because a
        reprocess runs a subset and the allocation then requires every other event to be final already (DR-17). Every
        ``consolidate_scenario`` job takes its output as input, so no event writes its region before the groups exist
        at their final shape. The runner always writes the flag: an analysis with the series toggle off, observation
        points set or a store the allocation refuses has nothing to write through, and its serial consolidate step
        then consolidates the series itself.
        """
        input_flags = ", ".join(
            f'expand("_status/{flag_prefix}_{model_type}_evt-{{event_id}}_complete.flag", event_id=SIM_IDS[:1])'
            for model_type in enabled_models
        )
        return f'''
rule allocate_timeseries:
    input: {input_flags}
    output: "_status/d_allocate_timeseries_complete.flag"
    priority: 100
    log: "{log_dir_str}/allocate_timeseries.log"
    conda: "{conda_env_path}"
    params:
        template_iloc=lambda wildcards: ILOC_BY_EVENT_ID[SIM_IDS[0]],
        scheduled_ilocs=lambda wildcards: " ".join(str(ILOC_BY_EVENT_ID[e]) for e in SIM_IDS),
    resources:
{allocate_resources}
    shell:
        """
        {self.python_executable} -m hhemt.consolidate_workflow \\
            {config_args} \\
            --compression-level {compression_level} \\
            --flag-output {{output}} \\
            --rule-name allocate_timeseries \\
            --allocate-timeseries \\
            --event-iloc {{params.template_iloc}} \\
            --scheduled-ilocs {{params.scheduled_ilocs}} \\
            2>&1 | tee {{log}}
        """
'''

    def _build_consolidate_scenario_rule_block(
        self,
        *,
        enabled_models: list[str],
        config_args: str,
        log_dir_str: str,
        conda_env_path: str,
        consolidate_scenario_resources: str,
        compression_level: int,
        flag_prefix: str = "d_process",
        writes_series: bool = False,
    ) -> str:
        """Emit a single ``rule consolidate_scenario`` block (wildcarded on event_id).

        Fans-in on every enabled model-type's ``d_process_{model_type}_evt-{event_id}_complete.flag``
        for a given event_id and runs ``consolidate_workflow --event-id {event_id}`` which writes
        the per-scenario DU sentinel at ``{scenario_dir}/_status/_du.json`` via
        ``du_sentinels.compute_and_write_scope_sentinel`` (compare-and-write semantics; mtime
        preserved when payload bytes are unchanged).

        This rule is deliberately NOT a member of the ``process_evt_{event_id}`` Snakemake group
        (removed 2026-07-19; the three ``process_{model_type}`` rules RETAIN their grouping, so
        the per-event group's SLURM scheduling-cost saving is preserved for them).

        ESTABLISHED (empirical, four cluster runs — see below): adding this rule to the group
        prevents the WHOLE group from being dispatched. No submission line, no
        ``.snakemake/slurm_logs/`` directory, no ``sacct`` row, and every member's ``log:`` file
        left at 0 bytes. That signature is easy to misread as a failure INSIDE the rule shell;
        it is not — a 0-byte ``log:`` means the member's shell never ran at all.

        DISPROVEN (do not reinstate this explanation): an earlier version of this docstring, and
        the message of commit 351818f, attributed the failure to ``GroupJob.is_local`` returning
        ``any(...)`` (``jobs.py:1708-1710``) routing the group to the local executor. That
        mechanism CANNOT fire for a grouped rule. Snakemake's own ``workflow.py:737-741`` gates the localrules
        path behind ``rule.group is None``, so ``workflow.is_local`` is False for every grouped
        rule regardless of ``localrules:`` / ``norun`` / ``is_template_engine``; the only other
        disjunct (``jobs.py:1039-1044``) requires ``SharedFSUsage.INPUT_OUTPUT not in
        shared_fs_usage``, which is False under the default ``SharedFSUsage.all()``
        (``settings/types.py:232``) that this profile inherits. Verified by direct probe under
        forced non-local exec: ``GroupJob.is_local=False`` with every member ``job.is_local=False``.
        The ROOT CAUSE remains UNKNOWN. Group-resource-constraint rejection was also ruled out
        (``resources.py:150-167`` raises a loud ``WorkflowError``, inconsistent with the observed
        silence). Diagnosing further needs the driver-side snakemake stdout / ``.snakemake/log/``
        from the failing runs, which was NOT retained and would now require deliberately
        re-inducing the failure to recapture.

        Empirically isolated to THIS rule's membership (do not re-add it without re-testing on a
        real cluster): Rivanna runs 17095105 / 17096574 / 17097334 each failed with the 4-member
        group, producing zero processed outputs; with this directive removed the three process rules
        dispatched as SLURM jobs 17102101/17102102/17102103 and succeeded, and this rule then ran as
        ``rule_consolidate_scenario`` (17102136) and wrote its flag + DU sentinel — 4 of 4 steps.
        The empirical result above is what is established; the mechanism is not. Note this rule is
        absent from ``localrules:``, the executor profile sets no ``shared-fs-usage``, and every
        emitted rule declares ``conda:`` — so none of those is the discriminator either.

        Guarded by ``tests/test_synth_container_mode.py::test_only_allowlisted_rules_declare_a_snakemake_group``,
        a MEMBERSHIP allowlist. A "grouped AND locally-dispatched" guard was considered and
        REJECTED: per the DISPROVEN paragraph above, ``Job.is_local`` is structurally False for
        every grouped rule, so such a guard could never fire and would manufacture false assurance.

        The output declaration ``_status/f_consolidate_scenario_evt-{event_id}_complete.flag``
        matches the existing letter-prefixed flag convention (``c_run_*``, ``d_process_*``,
        ``e_consolidate_complete``). The DU sentinel itself is a secondary output so consumer
        rules that declare it as ``input:`` get Snakemake-tracked mtime semantics.

        With the series toggle on it also takes ``_status/d_allocate_timeseries_complete.flag`` as input: the
        allocation lays out the series groups of the analysis store before any scenario writes its own region of them
        (``write_event_series``); with it off the rule only fans in the process flags and no allocation runs. The
        caller passes which case applies (``writes_series``), so this formatter reads no config.
        """
        input_flags = ", ".join(
            f'"_status/{flag_prefix}_{model_type}_evt-{{event_id}}_complete.flag"' for model_type in enabled_models
        )
        if writes_series:
            input_flags += ', "_status/d_allocate_timeseries_complete.flag"'
        return f'''
rule consolidate_scenario:
    input: {input_flags}
    output:
        flag="_status/f_consolidate_scenario_evt-{{event_id}}_complete.flag",
        du_sentinel="sims/{{event_id}}/_status/_du.json",
    priority: 100
    log: "{log_dir_str}/sims/consolidate_scenario_evt-{{event_id}}.log"
    conda: "{conda_env_path}"
    params:
        event_iloc=lambda wildcards: ILOC_BY_EVENT_ID[wildcards.event_id],
    resources:
{consolidate_scenario_resources}
    shell:
        """
        {self.python_executable} -m hhemt.consolidate_workflow \\
            {config_args} \\
            --compression-level {compression_level} \\
            --flag-output {{output.flag}} \\
            --rule-name consolidate_scenario \\
            --event-id {{wildcards.event_id}} \\
            --event-iloc {{params.event_iloc}} \\
            2>&1 | tee {{log}}
        """
'''

    def _build_member_write_through_rules(
        self,
        *,
        member_id,
        member_id_rule: str,
        analysis,
        sub_config_args: str,
        scheduled: list[tuple[str, int, list[str]]],
        log_dir_str: str,
        conda_env_path: str,
        compression_level: int,
    ) -> tuple[str, list[str]]:
        """Emit one member's allocation rule and one write-through rule per scheduled event (DR-20); return them.

        The master Snakefile of a sensitivity workflow consolidates each member with ``consolidate_{prefix}{member}``,
        whose serial step refuses a write-through-configured store that nothing allocated (DR-19). So each member
        configured for the write-through (``write_through_configured`` on the member's OWN analysis: the series
        toggle on and no observation points) gets the two rules a normal run has, each running ``consolidate_workflow``
        with the member's config arguments and ``--member-id``: an allocation rule over the member's store, whose input
        is the template event's flags (the first scheduled event) for every model the member runs, and one write-through
        rule per scheduled event, whose input is that event's flags and the member's allocation flag. The returned
        flag paths are the write-through outputs the caller adds to the member's consolidate rule, so its serial step
        finds every event final. ``scheduled`` holds ``(event_id, event_iloc, input flags)`` for every event the
        Snakefile schedules (the events of ``df_sims`` on the production master, the events with a run flag on the
        reprocess master, which DR-17 checks against the rest). A member not configured for the write-through, or with
        no scheduled event, gets neither rule: it is consolidated by the two passes by its configuration.
        """
        if not scheduled or not analysis.process.write_through_configured():
            return "", []
        cfg = analysis.cfg_analysis
        partition = cfg.hpc_setup_and_analysis_processing_partition
        allocate_resources = self._build_resource_block(
            partition=partition, runtime_min=30, mem_mb=8192, nodes=1, tasks=1, cpus_per_task=1
        )
        write_resources = self._build_resource_block(
            partition=partition, runtime_min=120, mem_mb=16384, nodes=1, tasks=1, cpus_per_task=4
        )
        allocation_flag = f"_status/d_allocate_timeseries_member-{member_id}_complete.flag"
        allocate_rule = f"allocate_timeseries_member_{member_id_rule}"
        _template_id, template_iloc, template_flags = scheduled[0]
        scheduled_ilocs = " ".join(str(iloc) for _event_id, iloc, _flags in scheduled)
        text = f'''
rule {allocate_rule}:
    input: {", ".join(f'"{flag}"' for flag in template_flags)}
    output: "{allocation_flag}"
    priority: 100
    log: "{log_dir_str}/sims/{allocate_rule}.log"
    conda: "{conda_env_path}"
    resources:
{allocate_resources}
    shell:
        """
        mkdir -p {log_dir_str}/sims {log_dir_str} _status
        {self.python_executable} -m hhemt.consolidate_workflow \\
            {sub_config_args} \\
            --compression-level {compression_level} \\
            --flag-output {{output}} \\
            --rule-name {allocate_rule} \\
            --member-id {member_id} \\
            --allocate-timeseries \\
            --event-iloc {template_iloc} \\
            --scheduled-ilocs {scheduled_ilocs} \\
            2>&1 | tee {{log}}
        """

'''
        write_flags: list[str] = []
        for event_id, event_iloc, event_flags in scheduled:
            event_id_rule = event_id.replace(".", "_").replace("-", "_")
            write_rule = f"write_timeseries_member_{member_id_rule}_evt_{event_id_rule}"
            write_flag = f"_status/f_write_timeseries_member-{member_id}_evt-{event_id}_complete.flag"
            write_flags.append(write_flag)
            text += f'''rule {write_rule}:
    input: {", ".join(f'"{flag}"' for flag in [*event_flags, allocation_flag])}
    output: "{write_flag}"
    priority: 100
    log: "{log_dir_str}/sims/{write_rule}.log"
    conda: "{conda_env_path}"
    resources:
{write_resources}
    shell:
        """
        mkdir -p {log_dir_str}/sims {log_dir_str} _status
        {self.python_executable} -m hhemt.consolidate_workflow \\
            {sub_config_args} \\
            --compression-level {compression_level} \\
            --flag-output {{output}} \\
            --rule-name {write_rule} \\
            --member-id {member_id} \\
            --event-id {event_id} \\
            --event-iloc {event_iloc} \\
            2>&1 | tee {{log}}
        """

'''
        return text, write_flags

    def generate_snakefile_content(
        self,
        process_system_level_inputs: bool = False,
        overwrite_system_inputs: bool = False,
        run_setup_phase: bool = True,
        recompile_if_already_done_successfully: bool = False,
        prepare_scenarios: bool = True,
        overwrite_scenario_if_already_set_up: bool = False,
        rerun_swmm_hydro_if_outputs_exist: bool = False,
        process_timeseries: bool = True,
        which: str = "TRITON",
        override_clear_raw: ClearRawValue | None = None,
        compression_level: int = 5,
        pickup_where_leftoff: bool = False,
        debug: bool = False,
        override_report_formats: list[str] | None = None,
        alive_by_token: dict[str, str] | None = None,
    ) -> str:
        """
        Generate Snakefile content with separate rules for prep, simulation, and processing.

        This creates a five-phase workflow:
        1. Setup: System inputs processing, and (native mode) the build assertion
        2. Scenario preparation: SWMM model generation (lightweight, 1 CPU)
        3. Simulation execution: TRITON-SWMM runs (resource-intensive, GPUs/CPUs)
        4. Output processing: Timeseries extraction and compression (I/O bound, 1-2 CPUs)
        5. Consolidation: Analysis-level output aggregation

        Parameters
        ----------
        process_system_level_inputs : bool
            If True, process system-level inputs (DEM, Mannings) in the setup rule
        overwrite_system_inputs : bool
            If True, overwrite existing system input files
        run_setup_phase : bool
            If True, the generated setup rule invokes ``python -m hhemt.setup_workflow``
            (system-input preprocessing plus the solver-tier verify arms); when this and
            ``process_system_level_inputs`` are both False the rule only touches its
            completion flag. It does NOT compile: no emitted setup rule carries a
            ``--compile-*`` flag, so the rule ASSERTS the solver tier rather than
            building it. In container mode it performs no
            such check, because the SIF carries the binary.
        recompile_if_already_done_successfully : bool
            Forwarded to the generated setup rule's ``hhemt.setup_workflow``
            invocation as ``--recompile-if-already-done``, where the flag has no reachable
            consumer: each of that module's three pass-downs to ``TRITONSWMM_system``
            sits behind an ``args.compile_*`` gate that no emitted rule sets.
            The parameter itself is NOT dead —
            ``TRITONSWMM_system.compile_TRITON_SWMM`` / ``compile_TRITON_only`` /
            ``compile_SWMM`` each read it — but only when called directly, never
            through this workflow.
        prepare_scenarios : bool
            If True, each simulation will prepare its scenario before running
        overwrite_scenario_if_already_set_up : bool
            If True, overwrite existing scenarios
        rerun_swmm_hydro_if_outputs_exist : bool
            If True, rerun SWMM hydrology model even if outputs exist
        process_timeseries : bool
            If True, process timeseries outputs after each simulation
        which : str
            Which outputs to process: "TRITON", "SWMM", or "both"
        override_clear_raw : ClearRawValue | None
            Runtime override for ``cfg_analysis.clear_raw`` threaded into the
            emitted ``--override-clear-raw <json>`` rule-shell arg. ``None``
            reads the YAML at runner-time.
        compression_level : int
            Compression level for output files (0-9)
        pickup_where_leftoff : bool
            If True, resume simulations from last checkpoint
        debug : bool
            The run's ``--debug`` flag, emitted as ``--debug`` on every run-simulation rule
            shell when True and on none when False, so the runner can make a coupled clean
            start keep the previous run's snapshot files.

        Returns
        -------
        str
            Complete Snakefile content as a string
        """
        from hhemt.run_plan import run_plan

        # Emit report templates (CSS, captions, Jinja2 workflow description) into
        # {analysis_dir}/report/ so Snakemake's --report engine can resolve the
        # caption= / report: paths inside generated rules at report-render time.
        _emit_report_artifacts(self.analysis_paths.analysis_dir)

        # ONE enumeration of what runs (ADR-4, DR-12). ``all_scenario_ids`` keeps a removed
        # event for the report pages; ``scenario_ids`` is the planning set SIM_IDS carries.
        plan = run_plan(self.analysis)
        all_event_ids = list(plan.all_scenario_ids)
        n_sims = len(all_event_ids)
        iloc_by_event_id = {all_event_ids[i]: i for i in range(n_sims)}
        # SIM_IDS holds the events that still have a per-event chain to plan: a removed event (analysis-level
        # record pending or done) is out, so no per-event rule, flag or _du.json of it is planned (D24 (g)). It is
        # read from the records only; generation performs no filesystem act. REPORT_EVENT_IDS keeps every event
        # because the per-event report pages read the tree and the records, and a render-floor force that deletes
        # every page must plan them all again.
        from hhemt.scenario_records import report_event_ids

        event_ids = list(plan.scenario_ids)
        report_ids = report_event_ids(all_event_ids)
        hpc_time_min = self.cfg_analysis.hpc_time_min_per_sim or 30

        mpi_ranks = self.cfg_analysis.n_mpi_procs or 1
        omp_threads = self.cfg_analysis.n_omp_threads or 1
        n_gpus = self.cfg_analysis.n_gpus or 0
        cpus_per_sim = mpi_ranks * omp_threads

        # The SLURM executor maps the `tasks` resource to --ntasks (non-GPU) or
        # --ntasks-per-gpu (gres-GPU), and `threads` to --cpus-per-task only (a fallback
        # used when no cpus_per_task resource is set). `threads` never governs --ntasks.
        # Verified against snakemake-executor-plugin-slurm v2.0.3 submit_string.py:79-128.
        # snakemake_threads below drives the Snakemake scheduler's local concurrency
        # accounting and the --cpus-per-task fallback — not --ntasks.
        snakemake_threads = cpus_per_sim

        # Conservative estimate: 2GB per CPU (can be made configurable later)
        mem_mb_per_sim = self.cfg_analysis.mem_gb_per_cpu * cpus_per_sim * 1000
        n_nodes = self.cfg_analysis.n_nodes or 1
        # Prefer the partition-sourced GPU topology + allocation flavor from
        # cfg_hpc_system when present; byte-identical legacy reads when absent.
        # The sim rules target hpc_ensemble_partition, so the topology is keyed
        # on that partition's PartitionSpec.
        gpus_per_node_config = self._resolve_gpus_per_node(self.cfg_analysis.hpc_ensemble_partition)
        gpu_alloc_mode = self._resolve_gpu_alloc_mode()

        # Get absolute path to conda environment file using helper
        conda_env_path = self._get_conda_env_path()
        config_args = self._get_config_args()
        # The SETUP rule (which in native mode asserts the GPU build)
        # and the SIM rule (which runs it) resolve GPU hardware/backend from the
        # ENSEMBLE (sim) partition's PartitionSpec via --target-partition. NB: the
        # ensemble partition (NOT the processing partition) is the source for the
        # setup rule too, because the build it checks for is the one the sims run.
        # Other rules keep the shared config_args (no --target-partition).
        gpu_compile_config_args = self._get_config_args(target_partition=self.cfg_analysis.hpc_ensemble_partition)
        skip_setup = not (process_system_level_inputs or run_setup_phase)

        # Make log dirs
        analysis_dir = self.analysis_paths.analysis_dir
        log_dir = self.analysis_paths.analysis_log_directory
        (analysis_dir / "_status").mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "sims").mkdir(parents=True, exist_ok=True)

        if skip_setup:
            setup_shell = '''"""
        touch {output}
        """
        '''
        else:
            setup_shell = f'''"""
        {self.python_executable} -m hhemt.setup_workflow \\
            {gpu_compile_config_args} \\
            {"--process-system-inputs " if process_system_level_inputs else ""}\\
            {"--overwrite-system-inputs " if overwrite_system_inputs else ""}\\
            {"--recompile-if-already-done " if recompile_if_already_done_successfully else ""}\\
            --flag-output {{output}} \\
            --rule-name setup \\
            2>&1 | tee {{log}}
        """'''

        # Build resource blocks using helper
        setup_resources = self._build_resource_block(
            partition=self.cfg_analysis.hpc_setup_and_analysis_processing_partition,
            runtime_min=self.cfg_analysis.hpc_runtime_min_for_setup,
            mem_mb=self.cfg_analysis.hpc_mem_allocation_for_setup_mb,
            nodes=1,
            tasks=1,
            cpus_per_task=1,
        )

        # Scenario preparation: lightweight (1 CPU, minimal memory)
        prep_resources = self._build_resource_block(
            partition=self.cfg_analysis.hpc_setup_and_analysis_processing_partition,
            runtime_min=self.cfg_analysis.prepare_runtime_min,
            mem_mb=self.cfg_analysis.mem_gb_per_cpu * 1000,
            nodes=1,
            tasks=1,
            cpus_per_task=1,
        )

        # In-rule processing: when the toggle is on AND processing is
        # requested, the sim rule absorbs the process step, so its allocation must cover
        # both: mem = max(sim, process), runtime = sim + process. OFF => +0 / max(x, 0),
        # byte-identical to a tree that has never heard of the field.
        _in_rule = bool(getattr(self.cfg_analysis, "process_in_sim_rule", False)) and process_timeseries
        _in_rule_extra_runtime_min = self.cfg_analysis.hpc_runtime_min_for_sim_output_processing if _in_rule else 0
        _in_rule_mem_floor_mb = self.cfg_analysis.hpc_mem_allocation_for_sim_output_processing_mb if _in_rule else 0

        # Simulation: resource-intensive (multi-CPU, GPUs, high memory)
        sim_resources = self._build_resource_block(
            partition=self.cfg_analysis.hpc_ensemble_partition,
            runtime_min=hpc_time_min + _in_rule_extra_runtime_min,
            mem_mb=max(mem_mb_per_sim, _in_rule_mem_floor_mb),
            nodes=n_nodes,
            tasks=mpi_ranks,
            cpus_per_task=omp_threads,
            gpus_total=n_gpus,
            gpus_per_node_config=gpus_per_node_config,
            gpu_hardware=self._resolve_gpu_hardware(self.cfg_analysis.hpc_ensemble_partition),
            gpu_alloc_mode=gpu_alloc_mode,
            mpi=(self.cfg_analysis.run_mode in ["hybrid", "mpi"]),
        )

        # Output processing: I/O bound (1-2 CPUs for compression)
        process_resources = self._build_resource_block(
            partition=self.cfg_analysis.hpc_setup_and_analysis_processing_partition,
            runtime_min=self.cfg_analysis.hpc_runtime_min_for_sim_output_processing,
            mem_mb=self.cfg_analysis.hpc_mem_allocation_for_sim_output_processing_mb,
            nodes=1,
            tasks=1,
            cpus_per_task=2,  # Parallel compression
        )

        # Consolidation resources
        consolidate_resources = self._build_resource_block(
            partition=self.cfg_analysis.hpc_setup_and_analysis_processing_partition,
            runtime_min=self.cfg_analysis.hpc_runtime_min_for_analysis_output_consolidation,
            mem_mb=self.cfg_analysis.hpc_mem_allocation_for_analysis_output_consolidation_mb,
            nodes=1,
            tasks=1,
            cpus_per_task=2,
        )

        log_dir_str = str(log_dir)
        analysis_id_str = str(self.cfg_analysis.analysis_id)
        # Auto-render — modeled as an explicit Snakemake rule (NOT an `onsuccess:`
        # hook). `onsuccess:` only fires when rules execute; on a fully up-to-date
        # workflow Snakemake exits with `Nothing to be done` and skips the hook,
        # so the report would never get rendered on resume runs. The render_report
        # rule (appended below) consumes plot outputs and emits
        # `analysis_report.{fmt}`; rule all lists those outputs as targets so the
        # DAG planner always considers them.
        # Backend-aware extension resolution. The per-rule emission already uses
        # _output_ext_for via __OUTPUT_EXT__ substitution; rule_all + render_report
        # inputs MUST match or Snakemake's DAG planner cannot resolve the wildcards.
        _ext = _resolve_rule_all_extensions(self._get_report_cfg_static_backend())

        # The rule_all + render_report input stems for the per-sim figures derive
        # from the SAME single-source helper as the rule OUTPUTS, so a future
        # stem-grammar change in report_plot_ids cannot desync inputs from outputs
        # (which would surface as a MissingInputException at DAG build).
        # {event_id} stays a literal Snakemake wildcard for the emitted expand().
        _ep_per_sim = _plot_output_template(
            renderer_kind="event_page",
            subdir="plots/per_sim/{event_id}",
            event_id="{event_id}",
        ).replace("__OUTPUT_EXT__", _ext["per_sim_event_page"])

        _render_plan = _render_target_plan(
            override_report_formats, _shape_report_cfg(self.analysis).interactive.report_html_mode
        )
        render_targets_in_rule_all = "".join(f",\n        {target}" for target in _render_plan.rule_all_targets)
        # Per-plot disable. The multisim rule all + render_report inputs are
        # literal lists (not renderer_selection loops), so build the active plot-input
        # items here — in the standard set's renderer order, filtered by
        # disabled_renderers — and interpolate them into BOTH so emission (the
        # dispatcher below) and enumeration stay in lockstep. Byte-identical to the
        # prior hardcoded lists when disabled_renderers == [].
        from hhemt.report_renderers._reporting_sets import renderer_active

        _disabled = self._resolve_disabled_renderers(self.analysis)
        _plot_items: list[str] = []
        if renderer_active("system_overview", _disabled):
            _plot_items.append(f'"plots/system_overview{_ext["system_overview"]}"')
        if renderer_active("per_sim", _disabled):
            # ONE composite page per event replaces the two per-figure entries.
            # This list feeds BOTH `rule all` and `render_report` (the
            # _render_report_input_block below reuses it), so the two surfaces
            # cannot drift out of lockstep -- which is what would otherwise
            # produce the "marked for report but does not exist"
            # WorkflowError.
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
        _plot_items.extend(
            f'"{tmpl.output_path_template.replace("__OUTPUT_EXT__", _ext["dem_processing"])}"'
            for tmpl in self._dem_processing_templates()
        )
        _rule_all_input_block = ",\n        ".join(
            [
                '"_status/e_consolidate_complete.flag"',
                '"scenario_status.csv"',
                '"workflow_summary.md"',
                *_plot_items,
            ]
        )
        _render_report_input_block = ",\n        ".join([*_plot_items, '"scenario_status.csv"'])
        snakefile_content = f'''# Auto-generated by TRITONSWMM_analysis

import os
import glob
import subprocess
from datetime import datetime as _dt
from hhemt.report_renderers._figure_emission import format_sources_rst as _fmt_sources_rst

try:
    from hhemt.provenance import _describe_version
    _toolkit_version = _describe_version()
except Exception:
    _toolkit_version = "unknown"

# Config dict consumed by report_templates/workflow_description.rst.j2
config["analysis_id"] = {analysis_id_str!r}
config["toolkit_version"] = _toolkit_version
config["n_sims"] = {n_sims}
config["is_sensitivity"] = False
config["report"] = {{"generated_at": _dt.now().isoformat(timespec="seconds")}}

report: "report/workflow_description.rst"

SIM_IDS = {event_ids!r}
REPORT_EVENT_IDS = {report_ids!r}
ILOC_BY_EVENT_ID = {iloc_by_event_id!r}
{LABEL_GLOBALS_BLOCK}

rule all:
    input:
        {_rule_all_input_block}{render_targets_in_rule_all},

# onsuccess: removed — `rule export_scenario_status` (added below) now produces
# scenario_status.csv and workflow_summary.md on the success path via the
# Snakemake DAG. The previous `onsuccess:` hook fired AFTER all rules
# completed, which is too late for the renderer rules that consume the CSV.

onerror:
    # Partial-run debugging fallback: when a rule earlier in the DAG fails,
    # the export rule never fires (its input flag is absent), so this hook
    # is the only path to a diagnostic CSV. Snakemake treats `onerror:` exit
    # codes as informational — the workflow has already failed.
    shell("""
        {self.python_executable} -m hhemt.export_scenario_status \\
            {config_args} \\
            > {log_dir_str}/export_scenario_status.log 2>&1
    """)

rule setup:
    output: "_status/a_setup_complete.flag"
    log: "{log_dir_str}/setup.log"
    conda: "{conda_env_path}"
    resources:
{setup_resources}
    shell:
        {setup_shell}
'''

        # Add scenario preparation rule if requested
        if prepare_scenarios:
            snakefile_content += f'''
rule prepare_scenario:
    input: "_status/a_setup_complete.flag"
    output: "_status/b_prepare_evt-{{event_id}}_complete.flag"
    priority: 10
    log: "{log_dir_str}/sims/prepare_evt-{{event_id}}.log"
    conda: "{conda_env_path}"
    params:
        event_iloc=lambda wildcards: ILOC_BY_EVENT_ID[wildcards.event_id],
    resources:
{prep_resources}
    shell:
        """
        {self.python_executable} -m hhemt.prepare_scenario_runner \\
            --event-iloc {{params.event_iloc}} \\
            {config_args} \\
            {"--overwrite-scenario-if-already-set-up " if overwrite_scenario_if_already_set_up else ""}\\
            {"--rerun-swmm-hydro " if rerun_swmm_hydro_if_outputs_exist else ""}\\
            --flag-output {{output}} \\
            --rule-name prepare_scenario \\
            --event-id {{wildcards.event_id}} \\
            2>&1 | tee {{log}}
        """
'''

        # Add simulation rules (separate rules per model type)
        sim_input = (
            "_status/b_prepare_evt-{event_id}_complete.flag" if prepare_scenarios else "_status/a_setup_complete.flag"
        )

        # Determine which model types are enabled: the run plan's keys, the ONE enumeration
        # (ADR-4, DR-12). The generator names no adapter of its own.
        enabled_models = list(plan.adapter_keys)

        if not enabled_models:
            raise ValueError("No adapters listed! List at least one adapter key in the analysis config's adapter_keys.")

        # Generate separate simulation rule for each enabled model type
        for model_type in enabled_models:
            # For SWMM, use fixed CPU-only resources (no GPU, limited threads).
            # The PARTITION must come from _cpu_sim_partition(), not the GPU ensemble
            # partition: this block already declares gpus_total=0, so the emitted sbatch
            # carries no --gres and a GRES-minimum QOS rejects it at submit time
            # (Rivanna -p gpu -> `sbatch: error: QOSMinGRES`, 0-byte log). See the
            # helper docstring for why a token --gres is not the answer.
            if _is_drainage_only(model_type):
                swmm_cpus = self.cfg_analysis.n_omp_threads or 1
                swmm_resources = self._build_resource_block(
                    partition=self._cpu_sim_partition(),
                    runtime_min=hpc_time_min + _in_rule_extra_runtime_min,
                    mem_mb=max(self.cfg_analysis.mem_gb_per_cpu * swmm_cpus * 1000, _in_rule_mem_floor_mb),
                    nodes=1,
                    tasks=1,
                    cpus_per_task=swmm_cpus,
                    gpus_total=0,  # SWMM has no GPU support
                    gpus_per_node_config=0,
                )
                model_resources = swmm_resources
                model_threads = swmm_cpus
            elif (_hecras_threads := _hecras_solve_threads(self.cfg_analysis, model_type)) is not None:
                # HEC-RAS: one CPU-only task whose CPUs are the solver's threads (hecras_threads).
                model_resources = self._build_resource_block(
                    partition=self._cpu_sim_partition(),
                    runtime_min=hpc_time_min + _in_rule_extra_runtime_min,
                    mem_mb=max(
                        self.cfg_analysis.mem_gb_per_cpu * _hecras_threads * 1000,
                        _in_rule_mem_floor_mb,
                        HECRAS_MIN_SIM_MEM_MB,
                    ),
                    nodes=1,
                    tasks=1,
                    cpus_per_task=_hecras_threads,
                    gpus_total=0,
                    gpus_per_node_config=0,
                )
                model_threads = _hecras_threads
            else:
                # TRITON and TRITON-SWMM use configured resources
                model_resources = sim_resources
                model_threads = snakemake_threads

            _loc = self._resolved_execution_locus
            # In-rule processing priorities. OFF => every operand collapses to today's literal.
            _sim_priority = (
                20 if _is_drainage_only(model_type) else 0
            )  # priority ladder: consolidate 100 > swmm 20 > prepare 10 > TRITON 0
            if _in_rule:
                _which_arg = _process_which_for(model_type)
                _in_rule_clear_raw_arg = (
                    f"--override-clear-raw '{json.dumps(override_clear_raw)}' "
                    if override_clear_raw is not None
                    else ""
                )
                _run_output_line = (
                    "    output:\n"
                    f'        c_run="_status/c_run_{model_type}_evt-{{event_id}}_complete.flag",\n'
                    f'        d_process="_status/d_process_{model_type}_evt-{{event_id}}_complete.flag"'
                )
                _run_flag_ref = "{output.c_run}"
                _run_defer_arg = "--defer-terminal-markers "
                _run_shell_tail = (
                    "            2>&1 | tee {log} && \\\n"
                    f"        {self._container_process_prefix}{self._process_python_executable} "
                    "-m hhemt.process_timeseries_runner \\\n"
                    "            --event-iloc {params.event_iloc} \\\n"
                    f"            {config_args} \\\n"
                    f"            --model-type {model_type} \\\n"
                    f"            --which {_which_arg} \\\n"
                    f"            {_in_rule_clear_raw_arg}\\\n"
                    f"            --compression-level {compression_level} \\\n"
                    "            --flag-output {output.d_process} \\\n"
                    f"            --rule-name run_{model_type} \\\n"
                    "            --write-terminal-markers \\\n"
                    "            --event-id {wildcards.event_id} \\\n"
                    "            2>&1 | tee -a {log}"
                )
            else:
                _run_output_line = f'    output: "_status/c_run_{model_type}_evt-{{event_id}}_complete.flag"'
                _run_flag_ref = "{output}"
                _run_defer_arg = ""
                _run_shell_tail = "            2>&1 | tee {log}"
            snakefile_content += f'''
rule run_{model_type}:
    input: "{sim_input}"
{_run_output_line}
    retries: {self._resolved_simulate_retries()}
    priority: {_sim_priority}
    log: "{log_dir_str}/sims/{model_type}_evt-{{event_id}}.log"
    conda: "{conda_env_path}"
    threads: {model_threads}
    params:
        event_iloc=lambda wildcards: ILOC_BY_EVENT_ID[wildcards.event_id],
    resources:
{model_resources}
    shell:
        """
        {self.python_executable} -m hhemt.run_simulation_runner \\
            --event-iloc {{params.event_iloc}} \\
            {gpu_compile_config_args} \\
            --model-type {model_type} \\
            {"--pickup-where-leftoff " if pickup_where_leftoff else ""}{"--debug " if debug else ""}{_run_defer_arg}\\
            --flag-output {_run_flag_ref} \\
            --rule-name run_{model_type} {"--execution-locus " + _loc + " " if _loc else ""}\\
            --event-id {{wildcards.event_id}} \\
{_run_shell_tail}
        """
'''

            # Graceful rerun: per alive (model_type, event_id) tuple matching
            # this model's rule_token prefix, append a concrete-output wait-rule
            # and a ``ruleorder`` directive that prefers it over the wildcard
            # ``rule run_{model_type}`` for that specific event_id. Snakemake
            # raises AmbiguousRuleException for two-rules-one-output without an
            # explicit ruleorder; the wildcard-vs-concrete output overlap IS
            # that ambiguity, and the ruleorder line is the documented
            # resolution (Snakemake docs § Handling Ambiguous Rules).
            # Cap the wait-rule poll at the waited-on sim's own
            # walltime+slack, bounded above by the optional override ceiling.
            # The wait-rule now detects job death in-loop (SLURM-liveness probe
            # in wait_for_sentinel_runner.py), so the cap is a pure backstop —
            # the operator's hpc_max_wait_for_inflight_min ceiling directly, not
            # the old walltime-derived min(). Queue-time is no longer truncated.
            wait_walltime_cap_min = self.cfg_analysis.hpc_max_wait_for_inflight_min
            _prefix = f"run_{model_type}_evt-"
            for rule_token in sorted(alive_by_token or {}):
                if not rule_token.startswith(_prefix):
                    continue
                event_id = rule_token[len(_prefix) :]
                flag_output_path = f"_status/c_run_{model_type}_evt-{event_id}_complete.flag"
                run_rule_inputs = (
                    [f"_status/b_prepare_evt-{event_id}_complete.flag"]
                    if prepare_scenarios
                    else ["_status/a_setup_complete.flag"]
                )
                sanitized = _sanitize_rule_name(rule_token)
                snakefile_content += f"\nruleorder: wait_for_{sanitized} > run_{model_type}\n\n"
                snakefile_content += self._emit_wait_for_sim_rule_block(
                    rule_token=rule_token,
                    flag_output_path=flag_output_path,
                    extra_output_paths=(
                        [f"_status/d_process_{model_type}_evt-{event_id}_complete.flag"] if _in_rule else None
                    ),
                    run_rule_inputs=run_rule_inputs,
                    wait_walltime_cap_min=wait_walltime_cap_min,
                )

        # Add output processing rules (one per model type) if requested
        if process_timeseries:
            # With in-rule processing the run rules already produce d_process;
            # a separate process rule would be a second producer of the same output.
            for model_type in [] if _in_rule else enabled_models:
                # The runner's --which scope is the adapter's own declaration, never a key chain.
                which_arg = _process_which_for(model_type)

                snakefile_content += self._build_process_rule_block(
                    model_type,
                    which_arg=which_arg,
                    config_args=config_args,
                    log_dir_str=log_dir_str,
                    conda_env_path=str(conda_env_path),
                    process_resources=process_resources,
                    compression_level=compression_level,
                    override_clear_raw=override_clear_raw,
                )

            # Per-scenario consolidate rule: fans-in on all enabled model_types' process flags
            # for a given event_id and writes the per-scenario _du.json sentinel exactly once.
            # Resource block: lightweight for the DU sentinel alone, larger when the job also writes its own event's
            # series into the allocated analysis store (_consolidate_scenario_resources says by how much). It is NOT
            # grouped with the per-event process rules (_build_consolidate_scenario_rule_block says why), so it is
            # submitted as its own job.
            consolidate_scenario_resources = self._consolidate_scenario_resources()
            writes_series = bool(getattr(self.cfg_analysis, "toggle_consolidate_timeseries", False))
            if writes_series:
                snakefile_content += self._build_allocate_timeseries_rule_block(
                    enabled_models=enabled_models,
                    config_args=config_args,
                    log_dir_str=log_dir_str,
                    conda_env_path=str(conda_env_path),
                    allocate_resources=self._allocate_timeseries_resources(),
                    compression_level=compression_level,
                )
            snakefile_content += self._build_consolidate_scenario_rule_block(
                enabled_models=enabled_models,
                config_args=config_args,
                log_dir_str=log_dir_str,
                conda_env_path=str(conda_env_path),
                consolidate_scenario_resources=consolidate_scenario_resources,
                compression_level=compression_level,
                writes_series=writes_series,
            )

        # Consolidation rule depends on final output of each model type
        # Build list of all output flags from all enabled models
        consolidate_inputs = []
        if process_timeseries:
            # Per-scenario consolidate rules (one per event_id) fan-in on the N
            # per-model-type process flags AND write the per-scenario DU sentinel.
            # The analysis-level consolidate waits for every per-scenario consolidate
            # to finish — a K-input dependency instead of the prior N×K.
            consolidate_inputs.append(
                'expand("_status/f_consolidate_scenario_evt-{event_id}_complete.flag", event_id=SIM_IDS)'
            )
        else:
            # No per-scenario consolidate exists when process_timeseries is False;
            # fall back to depending directly on the per-(event, model_type) run flags.
            for model_type in enabled_models:
                flag_pattern = f"c_run_{model_type}_evt-{{event_id}}_complete.flag"
                consolidate_inputs.append(f'expand("_status/{flag_pattern}", event_id=SIM_IDS)')

        # Join all input patterns
        consolidate_input_str = " + ".join(consolidate_inputs)

        snakefile_content += self._build_consolidate_rule_block(
            consolidate_input_str=consolidate_input_str,
            which=which,
            config_args=config_args,
            log_dir_str=log_dir_str,
            conda_env_path=str(conda_env_path),
            consolidate_resources=consolidate_resources,
            compression_level=compression_level,
        )
        # Registry-driven plot-rule dispatch: the active set's
        # renderer_selection (default → its eight renderers in order) is the
        # single source of which renderers fire. Replaces the hardcoded call list.
        snakefile_content += self._emit_active_set_plot_rules(
            self._resolve_active_reporting_set(self.analysis),
            input_flag="_status/e_consolidate_complete.flag",
            disabled=_disabled,
        )
        # export_scenario_status: set-invariant, non-figure workflow rule
        # (scenario_status.csv + a top-level localrules:); intentionally NOT a
        # renderer_selection entry; emitted as a dispatcher sibling in
        # its historical trailing position (multisim has no conditional renderers,
        # so no interleave hook).
        snakefile_content += self._build_export_scenario_status_rule(
            input_flag="_status/e_consolidate_complete.flag",
        )

        # Render-report rule (replaces the broken onsuccess auto-render).
        # Wildcarded on `format` — fires once per `analysis_report.{fmt}` target
        # listed in `rule all`. Inputs mirror the plot outputs so Snakemake's
        # DAG planner re-fires the render whenever any plot is newer than the
        # existing report, and skips it when the report is current.
        snakefile_content += f'''
rule render_report:
    input:
        {_render_report_input_block},
{_render_plan.rule_head(log_dir_str)}
    resources:
{
            self._build_resource_block(
                partition=self.cfg_analysis.hpc_setup_and_analysis_processing_partition,
                runtime_min=30,
                mem_mb=self.cfg_analysis.mem_gb_per_cpu * 1000,
                nodes=1,
                tasks=1,
                cpus_per_task=1,
            )
        }
    shell:
        """
        {self.python_executable} -m hhemt.render_report_runner \\
            {config_args}{self._report_config_args()} \\
{_render_plan.format_shell_line}            2>&1 | tee {{log}}
        """
'''
        return snakefile_content

    def _build_plot_rule_block_per_analysis_summary(
        self,
        input_flag: str = "_status/e_consolidate_complete.flag",
        *,
        ctx: RuleEmissionContext | None = None,
    ) -> str:
        """Generate the Snakemake rule for the per-analysis summary table.

        Produces `plots/per_analysis/summary_table.html` — a Tabulator data
        grid (n sims, expected total, n successful/pending/failed, enabled
        model types, sensitivity-analysis mode).

        ``input_flag`` defaults to the regular multisim consolidation flag
        (`e_consolidate_complete`); the sensitivity master Snakefile passes
        `f_consolidate_experiment_complete.flag` instead.
        """
        if ctx is None:
            ctx = self._make_rule_emission_context(static_backend=self._get_report_cfg_static_backend())
        spec = RuleSpec(
            rule_name="plot_per_analysis_summary_table",
            renderer_module="per_analysis_summary",
            input_flags=(input_flag,),
            output_path_template="plots/per_analysis/summary_table__OUTPUT_EXT__",
            source_paths=(),
            sources_from_manifest=True,
            wildcards=(),
            extra_cli_flags=(),
            extra_params=(),
            report_kwargs={
                "caption": "report/captions/per_analysis_summary_table.rst",
                "category": "Workflow Status",
                "subcategory": "Workflow Health Summary",
                "labels": '{"figure": "Summary table"}',
            },
            resources_yaml="mem_mb=2000, time_min=5",
            log_path_template="logs/plots/per_analysis_summary_table.log",
            # scenario_status.csv is produced by the `export_scenario_status`
            # rule (same consolidation-flag input). Without this dependency the
            # two rules race after the flag; when this plot rule wins the CSV is
            # absent and the renderer's fallback path reads per-scenario logs +
            # the coupled `out_tritonswmm/swmm/hydraulics.rpt`, which the
            # renderer-IO provenance audit flags as an undeclared read. Making
            # the CSV a hard DAG input forces the renderer's CSV-authoritative
            # path (reads only the CSV), matching plot_scenario_status_appendix
            # and plot_errors_and_warnings, which already declare it.
            additional_inputs=("scenario_status.csv",),
        )
        return _emit_plot_rule(spec, ctx)

    def _build_plot_rule_block_scenario_status_appendix(
        self,
        input_flag: str = "_status/e_consolidate_complete.flag",
        *,
        ctx: RuleEmissionContext | None = None,
    ) -> str:
        """Generate the Snakemake rule for the scenario_status.csv Appendix table.

        Produces `plots/appendix/scenario_status.html` —
        an inline-styled HTML table rendered from `analysis_dir / scenario_status.csv`
        (written by the `export_scenario_status` Snakemake rule on the success
        path; the `onerror:` hook is retained as a partial-run debugging
        fallback). Sidebar category is "Appendix"; the comparator-fallback in
        the category-order post-process places it after all known categories
        alphabetically.

        ``input_flag`` defaults to the regular multisim consolidation flag;
        the sensitivity master Snakefile passes the master flag instead.
        """
        if ctx is None:
            ctx = self._make_rule_emission_context(static_backend=self._get_report_cfg_static_backend())

        spec = RuleSpec(
            rule_name="plot_scenario_status_appendix",
            renderer_module="scenario_status_appendix",
            input_flags=(input_flag,),
            output_path_template="plots/appendix/scenario_status__OUTPUT_EXT__",
            source_paths=(),
            sources_from_manifest=True,
            wildcards=(),
            extra_cli_flags=(),
            extra_params=(),
            report_kwargs={
                "caption": "report/captions/scenario_status_appendix.rst",
                "category": "Appendix",
                "subcategory": "Scenario Status",
                "labels": '{"figure": "Per-scenario status table"}',
            },
            resources_yaml="mem_mb=1000, time_min=5",
            log_path_template="logs/plots/scenario_status_appendix.log",
            additional_inputs=("scenario_status.csv",),
        )
        return _emit_plot_rule(spec, ctx)

    def _build_plot_rule_block_errors_and_warnings(
        self,
        input_flag: str = "_status/e_consolidate_complete.flag",
        *,
        ctx: RuleEmissionContext | None = None,
    ) -> str:
        """Generate the Snakemake rule for the Errors and Warnings validation report.

        Produces `plots/errors_and_warnings/validation_report.html` — renders the
        persisted `validation_report.json` read-model (via `load_validation_report`,
        never `validate_analysis` at render time) as a structured pass/fail report:
        overall banner; system-level checks; aggregate per-scenario checks;
        resource-utilization mismatches; granular per-scenario failures. Replaces an
        earlier placeholder injection for "Errors and Warnings".

        ``input_flag`` defaults to the regular multisim consolidation flag;
        the sensitivity master Snakefile passes the master flag instead.
        """
        if ctx is None:
            ctx = self._make_rule_emission_context(static_backend=self._get_report_cfg_static_backend())

        spec = RuleSpec(
            rule_name="plot_errors_and_warnings",
            renderer_module="errors_and_warnings",
            input_flags=(input_flag,),
            output_path_template="plots/errors_and_warnings/validation_report__OUTPUT_EXT__",
            source_paths=(),
            sources_from_manifest=True,
            wildcards=(),
            extra_cli_flags=(),
            extra_params=(),
            report_kwargs={
                "caption": "report/captions/errors_and_warnings.rst",
                "category": "Errors and Warnings",
                "subcategory": "Validation Report",
                "labels": '{"figure": "Validation report"}',
            },
            resources_yaml="mem_mb=1000, time_min=5",
            log_path_template="logs/plots/errors_and_warnings.log",
            # validation_report.json is the READ-MODEL this renderer transcribes
            # (errors_and_warnings.render -> load_validation_report; never
            # validate_analysis at render time). Without it as a
            # declared input, Snakemake has no dependency on the read-model and a
            # re-persist never re-renders. Observed on a report built at toolkit commit
            # 01655abb60c2: the persisted JSON carried 14 checks all passing while the
            # shipped HTML rendered an 11-check model with `EDA calc ran` FAILING at
            # `eda_dir_exists=False` -- the HTML predated analysis.eda(), and in that
            # generation persist_validation_report re-ran afterwards (from the
            # consolidate and export_scenario_status runners) with no re-render. Today
            # the re-persists are export_scenario_status.main's post-CSV call and
            # TRITONSWMM_analysis.eda's.
            additional_inputs=("scenario_status.csv", "validation_report.json"),
        )
        return _emit_plot_rule(spec, ctx)

    def _build_export_scenario_status_rule(
        self,
        input_flag: str = "_status/e_consolidate_complete.flag",
    ) -> str:
        """Emit a Snakemake rule that writes scenario_status.csv and workflow_summary.md.

        Replaces the previous onsuccess/onerror hook mechanism on the success
        path. The hook fired AFTER all rules — including the rules that read
        the CSV — completed, producing a false-positive 'CSV missing' warning
        in the rendered Errors and Warnings page. Promoting the export to a
        regular rule lets Snakemake's DAG scheduler order the CSV write before
        any rule that consumes it. The onerror: hook is retained separately as
        a partial-run debugging fallback.

        Listed under `localrules:` so it runs on the local executor — the rule
        is a sub-second CSV write against in-memory log JSON; dispatching it
        as a separate sbatch job under multi_sim_run_method='batch_job' would
        add ~10-30s of queue latency for zero work.

        ``input_flag`` defaults to the regular multisim consolidation flag;
        the sensitivity-master Snakefile passes the master flag instead.

        The rule's second input is the toolkit-build stamp
        (``_TOOLKIT_BUILD_STAMP_REL``). Its content changes exactly when the running
        build changes, which re-fires this rule -- and through the declared readers
        the pages and the report -- on a render-only re-run after a toolkit upgrade,
        when no consolidation flag has moved. ``_write_snakefile_atomic`` writes the
        stamp for any Snakefile whose content names it, so a Snakefile emitted from
        here must be written through that function. A hand-written copy placed in a
        tree without the stamp fails at DAG build with a MissingInputException naming it.
        """
        log_dir = self.analysis.analysis_paths.analysis_dir / "logs"
        log_dir_str = str(log_dir)
        config_args = self._get_config_args()
        conda_env_path = str(self._get_conda_env_path())
        resources_block = self._build_resource_block(
            partition=self.cfg_analysis.hpc_setup_and_analysis_processing_partition,
            runtime_min=10,
            mem_mb=1000,
            nodes=1,
            tasks=1,
            cpus_per_task=1,
        )
        return f'''
localrules: export_scenario_status

rule export_scenario_status:
    input:
        "{input_flag}",
        "{_TOOLKIT_BUILD_STAMP_REL}",
    output:
        csv = "scenario_status.csv",
        md  = "workflow_summary.md",
        # The read-model is written by THIS rule's shell (the post-CSV
        # persist_validation_report call in export_scenario_status.main) and was previously
        # undeclared. Snakemake builds its DAG from declared interfaces, so an undeclared
        # side-effect write to a file that plot_errors_and_warnings declares as an INPUT
        # (_build_plot_rule_block_errors_and_warnings) cannot propagate: the plot
        # rule is evaluated against the JSON's mtime at BUILD time, classified up to date,
        # excluded -- and then this rule rewrites the JSON after the DAG is fixed, creating
        # an inversion with no scheduled consumer.
        #
        # SAFETY (measured): two rules declaring one output is NOT a silent smell
        # -- Snakemake raises AmbiguousRuleException at DAG BUILD naming both rules. This
        # declaration does not create that case: no other rule declares or writes the
        # read-model; its only other writer, TRITONSWMM_analysis.eda, runs in-process
        # outside the workflow and declares nothing. The invariant this rests on is that the
        # read-model stays declared in EXACTLY ONE rule; break it and the failure is loud.
        #
        # SCOPE, stated so this is not over-read: declaring the output is a real fix for a
        # real defect. It is NOT established as the cause of the 2026-08-13 failures --
        # run 3's job stats ("all 1, render_report 1, total 2") show this rule never ran,
        # so something else wrote the read-model at 01:44:50, and that writer is
        # analysis.eda(), which calls persist_validation_report in-process, outside the
        # workflow.
        read_model = "validation_report.json",
    log: "{log_dir_str}/export_scenario_status.log"
    conda: "{conda_env_path}"
    resources:
{resources_block}
    shell:
        """
        {self.python_executable} -m hhemt.export_scenario_status \\
            {config_args} \\
            2>&1 | tee {{log}}
        """
'''

    def _build_plot_rule_block_per_sim(self, *, ctx: RuleEmissionContext | None = None) -> str:
        """Generate the per-event page plot rule, wildcarded over event_id.

        The caption's Sources block is read from the figure's manifest when the report is
        built (see ``_sources_rst_from_manifest``), so no source list is declared here. The
        wildcards' `event_id` is mapped to the integer `event_iloc` argument expected by the
        renderer CLI via the Snakefile-level `ILOC_BY_EVENT_ID` dict (set alongside
        `SIM_IDS` in `generate_snakefile_content`).
        """
        if ctx is None:
            ctx = self._make_rule_emission_context(static_backend=self._get_report_cfg_static_backend())

        page_spec = RuleSpec(
            rule_name="plot_per_sim_event_page",
            renderer_module="per_sim_event_page",
            input_flags=("_status/e_consolidate_complete.flag",),
            output_path_template=_plot_output_template(
                renderer_kind="event_page",
                subdir="plots/per_sim/{event_id}",
                event_id="{event_id}",
            ),
            source_paths=(),
            sources_from_manifest=True,
            wildcards=("event_id",),
            extra_cli_flags=("--event-iloc {params.event_iloc}",),
            extra_params=(("event_iloc", "lambda w: ILOC_BY_EVENT_ID[w.event_id]"),),
            report_kwargs={
                # SOURCED from the registry. The hand-written copy here is why a43c2822's
                # user-defined event labels reached the bundle path and never the source.
                **_registry_report_kwargs("plot_per_sim_event_page"),
            },
            resources_yaml="mem_mb=8000, time_min=30",
            log_path_template="logs/plots/per_sim_event_page_{event_id}.log",
        )
        return _emit_plot_rule(page_spec, ctx)

    def generate_snakemake_config(self, mode: Literal["local", "slurm", "single_job"]) -> dict:
        """
        Generate dynamic snakemake config based on analysis_config and system_config.

        Supports three execution modes:
        - local: Uses cores based on system capabilities
        - slurm: Uses 'executor: slurm' with job steps (many SLURM jobs)
        - single_job: Behaves like local execution but respects SLURM allocation
          (one SLURM job with many srun tasks inside)

        Parameters
        ----------
        mode : Literal["local", "slurm", "single_job"]
            Execution mode (local, slurm, or single_job)

        Returns
        -------
        dict
            Snakemake configuration dictionary
        """
        # Base config shared by all modes
        config = {
            "use-conda": False,
            "conda-frontend": "mamba",
            "printshellcmds": True,
            "rerun-incomplete": True,
            "keep-going": True,
            # Narrowed to mtime only so a resume after driver/orchestrator death
            # cannot re-fire COMPLETED sims via the `input` trigger (which would waste
            # GPU-days). The mtime trigger still covers every legitimate rerun the
            # toolkit relies on — including the per-member_id fingerprint mechanism
            # (member-{id}_inputs.json bumps mtime on content change; see the comment
            # near the fingerprint write site) and missing-output reruns after the
            # submission reconciliation reclaims a DEAD token. The delete path
            # (_submit_delete_snakemake: mtime,input) and both submit_reprocess_workflow
            # methods (mtime) set --rerun-triggers explicitly on the CLI, which
            # overrides this profile default under configargparse precedence, so they
            # are unaffected.
            "rerun-triggers": ["mtime"],
        }
        assert isinstance(self.cfg_analysis.local_cpu_cores_for_workflow, int), (
            "local_cpu_cores_for_workflow must be specified for local runs"
        )
        if mode == "local":
            config.update(
                {
                    "cores": self.cfg_analysis.local_cpu_cores_for_workflow,
                    "keep-going": True,
                }
            )
            # `local_gpus_for_workflow` is the GPU count Snakemake may schedule on this
            # machine: a global `gpu` resource limit, the resource a GPU rule's `gpu=`
            # declares. None emits no key, so the profile is byte-identical to a run
            # that never set it.
            if self.cfg_analysis.local_gpus_for_workflow is not None:
                config["resources"] = [f"gpu={self.cfg_analysis.local_gpus_for_workflow}"]
        elif mode == "single_job":
            # Single-job mode: cores and GPU resources set dynamically via CLI in SBATCH script
            # Don't set cores or resources here - will be passed via CLI args in SBATCH script
            config.update(
                {
                    "keep-going": True,  # Continue other sims if one fails
                    "latency-wait": 60,
                }
            )
        else:  # slurm
            # SLURM mode: support both modern executor and legacy cluster modes
            slurm_partition = self.cfg_analysis.hpc_ensemble_partition
            # The concurrency cap lives on hpc_system_config.max_concurrent_jobs.
            max_concurrent = self.cfg_hpc_system.max_concurrent_jobs if self.cfg_hpc_system else None
            assert isinstance(max_concurrent, int), (
                "hpc_system_config.max_concurrent_jobs is required for generate_snakemake_config (slurm mode)"
            )
            # Modern executor mode: uses 'executor: slurm' with job steps
            config.update(
                {
                    "executor": "slurm",
                    "jobs": max_concurrent,
                    "latency-wait": 60,
                    # 9.15.0: `max-jobs-per-second` is parsed and IGNORED because the
                    # `--max-jobs-per-timespan` default ("100/1s") is never None; only the
                    # timespan form reaches JobRateLimiter. Same 5 jobs/s intent, live key.
                    "max-jobs-per-timespan": "5/1s",
                    "max-status-checks-per-second": 10,
                    # Retain the executor's per-job log tree. The SLURM executor plugin
                    # writes `{logdir}/rule_{rule}/{wildcards}/{jobid}.log` at submit --
                    # the only complete jobid -> rule + wildcards record the toolkit has,
                    # and the one `status_flags.harvest_slurm_job_index` already reads.
                    # But `keep_successful_logs` defaults False and the plugin unlinks
                    # each log on COMPLETED, so the harvest saw only FAILED jobs:
                    # measured 5 of 771 allocations, which is the whole of the labelling
                    # ceiling the report discloses. These two keys are the enabling
                    # change -- an empty text file per job, in exchange for a complete
                    # and durable identity map. `delete-logfiles-older-than` defaults to
                    # 10 DAYS, which would silently re-lose coverage part-way through a
                    # long benchmarking campaign; 0 disables that sweep.
                    "slurm-keep-successful-logs": True,
                    "slurm-delete-logfiles-older-than": 0,
                    # Auto-retry jobs that SLURM marks FAILED (e.g. transient
                    # `srun` step glitches: "Unable to confirm allocation ...
                    # Invalid job id"). NOTE: this does NOT rescue a job that
                    # hangs in SLURM state RUNNING after its inner command
                    # exits — Snakemake waits for that job until its own
                    # --time wall-limit regardless of restart-times. The
                    # hung-RUNNING case is a SLURM-infra transient not
                    # fixable toolkit-side. All reprocess-path rules
                    # (plot/consolidate/render) are idempotent re-derivations,
                    # so a retried payload re-run is safe. A walltime kill is a
                    # SLURM TIMEOUT (a terminal FAILED state, not hung-RUNNING),
                    # so it IS rescued by restart-times — this is what drives the
                    # hotstart-resume sweep's automatic completion.
                    #
                    # Global baseline for directive-less rules (process/consolidate/
                    # plot/render carry no per-rule retries:, so they inherit this).
                    # Simulate rules carry an explicit retries: {simulate} directive
                    # that OVERRIDES this (snakemake 9.15.0 Rule.restart_times,
                    # rules.py:158-165). Override-resolved from _override_hpc_restart_times_other:
                    # a runtime override wins over the config.
                    "restart-times": (
                        self._override_hpc_restart_times_other
                        if self._override_hpc_restart_times_other is not None
                        else self.cfg_analysis.hpc_restart_times_other
                    ),
                    "default-resources": [
                        "nodes=1",
                        "mem_mb=2000",
                        "runtime=30",
                        f"slurm_partition={slurm_partition}",
                        f"slurm_account={self._resolve_account()}",
                    ],
                    # The global in-flight CPU bag, registered ONLY when
                    # hpc_system_config.max_concurrent_cpus is set. Absent-not-null:
                    # the dict-splat contributes no key when unset, so the emitted
                    # config.yaml gains no line and is byte-identical to today's.
                    # slurm mode ONLY -- under local/single_job the driver sits in a
                    # fixed allocation where `_cores` actually binds (it is forced to
                    # sys.maxsize only when `_nodes` is set, job_scheduler.py:104-106),
                    # so a second ceiling there would be inert.
                    **(
                        {"resources": [f"hhemt_cpus={self.cfg_hpc_system.max_concurrent_cpus}"]}
                        if self.cfg_hpc_system is not None and self.cfg_hpc_system.max_concurrent_cpus is not None
                        else {}
                    ),
                    # NOTE: no `slurm: {sbatch: {...}}` block is emitted — it is a
                    # `--cluster`-generic-executor key shape the modern
                    # `executor: slurm` plugin ignores (slurm_partition/slurm_account
                    # come from default-resources above); snakemake 9's profile
                    # parser silently drops it.
                }
            )

        self._merge_executor_profile_extras(config)
        return config

    def _merge_executor_profile_extras(self, config: dict) -> None:
        """Merge ``hpc_system_config.executor_profile_extras`` into the generated profile dict.

        The extras are plugin-level settings the toolkit does not model, merged after
        the toolkit's own keys. ``hpc_system_config`` already refuses a
        ``set-resources`` / ``default-resources`` entry that names a toolkit-emitted
        resource at load time. A key the toolkit also emits is merged where merging
        has one meaning (two lists concatenate, extras last; two mappings update,
        extras last) and refused otherwise, because a second value for a key the
        toolkit models would silently replace the toolkit's. An empty mapping, or no
        ``hpc_system_config``, leaves ``config`` unchanged, so today's profile is
        written byte for byte.
        """
        extras = self.cfg_hpc_system.executor_profile_extras if self.cfg_hpc_system is not None else None
        if not extras:
            return
        for key, value in extras.items():
            if key not in config:
                config[key] = value
            elif isinstance(config[key], list) and isinstance(value, list):
                # Snakemake keeps the LAST of two entries that name one resource, so an extras
                # entry that repeats a resource name the toolkit already emits would silently
                # replace the toolkit's value (the in-flight CPU cap, the account, the local GPU
                # limit). Refuse, naming the resource and the two sources.
                own = {str(e).split("=", 1)[0].strip(): str(e) for e in config[key]}
                for extra_entry in value:
                    name = str(extra_entry).split("=", 1)[0].strip()
                    if name in own:
                        raise ConfigurationError(
                            field=f"executor_profile_extras.{key}",
                            message=(
                                f"Resource '{name}' is set twice in the profile key '{key}': by the toolkit "
                                f"('{own[name]}') and by executor_profile_extras ('{extra_entry}'). "
                                f"Snakemake keeps the last entry, so the extras entry would replace the "
                                f"toolkit's value. Remove '{name}' from executor_profile_extras."
                            ),
                            config_path=None,
                        )
                config[key] = [*config[key], *value]
            elif isinstance(config[key], dict) and isinstance(value, dict):
                config[key] = {**config[key], **value}
            else:
                raise ConfigurationError(
                    field=f"executor_profile_extras.{key}",
                    message=(
                        f"'{key}' is a Snakemake profile key the toolkit emits itself, and "
                        f"executor_profile_extras cannot replace it. Remove it from "
                        f"executor_profile_extras."
                    ),
                    config_path=None,
                )

    def write_snakemake_config(self, config: dict, mode: Literal["local", "slurm", "single_job"]) -> Path:
        """
        Write snakemake config to analysis directory.

        Parameters
        ----------
        config : dict
            Snakemake configuration dictionary
        mode : Literal["local", "slurm", "single_job"]
            Execution mode (local, slurm, or single_job)

        Returns
        -------
        Path
            Path to the written config directory
        """
        config_dir = self.analysis_paths.analysis_dir / ".snakemake_profile" / mode
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / "config.yaml"

        with open(config_path, "w") as f:
            yaml.dump(
                config,
                f,
                default_flow_style=False,
                sort_keys=False,
                width=float("inf"),  # Prevent YAML from breaking long lines
            )

        return config_dir

    def _generate_single_job_submission_script(
        self,
        snakefile_path: Path,
        config_dir: Path,
        override_hpc_total_nodes: int | None = None,
        extra_sbatch_args: list[str] | None = None,
    ) -> Path:
        """
        Generate SLURM batch script that runs Snakemake.

        For 1_job_many_srun_tasks mode, this requests exclusive access to nodes
        specified by hpc_total_nodes. Concurrency is determined dynamically from
        the SLURM allocation rather than being pre-calculated.

        Parameters
        ----------
        snakefile_path : Path
            Path to the Snakefile
        config_dir : Path
            Path to the Snakemake profile config directory
        override_hpc_total_nodes : int | None
            If provided, overrides cfg_analysis.hpc_total_nodes for this submission
            without mutating the config object. Only valid for 1_job_many_srun_tasks mode.

        Returns
        -------
        Path
            Path to the generated batch script
        """
        import hhemt.utils as ut

        batch_log_path = self.analysis.analysis_paths.analysis_log_directory / "_slurm_logs"
        batch_log_path.mkdir(exist_ok=True, parents=True)
        # Get per-simulation resource requirements (without requiring totals)
        sim_resources = self.analysis._resource_manager._get_simulation_resource_requirements()

        # Get total nodes — use override if provided, otherwise fall back to config
        total_nodes = (
            override_hpc_total_nodes if override_hpc_total_nodes is not None else self.cfg_analysis.hpc_total_nodes
        )  # noqa: E501
        assert isinstance(total_nodes, int), "hpc_total_nodes required for 1_job_many_srun_tasks mode"

        # Get job duration
        job_time = self.cfg_analysis.hpc_total_job_duration_min
        assert isinstance(job_time, int), "hpc_total_job_duration_min required"

        assert self.analysis.in_slurm, "_generate_submission_script only makes sense to run in a SLURM environment."

        # Convert to HH:MM:SS format
        hours = job_time // 60
        minutes = job_time % 60
        estimated_time = f"{hours:02d}:{minutes:02d}:00"

        # additional_sbatch_args is computed below after gpu_directive is set
        # (it needs gpu_directive for the override-detection map).

        modules = self._resolve_additional_modules()
        module_load_cmd = ""
        if modules:
            module_load_cmd = f"module load {modules}"

        # Conda initialization for non-interactive shells
        # In SLURM batch scripts, conda's shell integration is not automatically available
        # Strategy: After module load sets CONDA_EXE, use conda's shell hook to initialize
        conda_init_cmd = """
# Initialize conda for non-interactive shell (required in SLURM batch scripts)
# After 'module load miniforge3', CONDA_EXE is set by the module system
# Use conda's shell hook for robust initialization
if [ -n "${CONDA_EXE}" ]; then
    eval "$(${CONDA_EXE} shell.bash hook)"
elif [ -f "${CONDA_PREFIX}/../etc/profile.d/conda.sh" ]; then
    source "${CONDA_PREFIX}/../etc/profile.d/conda.sh"
else
    echo "ERROR: Cannot find conda initialization. CONDA_EXE and CONDA_PREFIX are both unset."
    echo "  CONDA_EXE=${CONDA_EXE:-<not set>}"
    echo "  CONDA_PREFIX=${CONDA_PREFIX:-<not set>}"
    exit 1
fi

conda activate hhemt

# Fix for Frontier: conda activate in SLURM batch scripts doesn't add lib to LD_LIBRARY_PATH
# Explicitly add conda lib directory to ensure shared libraries (like libproj.so.25) are found
if [ -n "${CONDA_PREFIX}" ]; then
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"
    echo "Added ${CONDA_PREFIX}/lib to LD_LIBRARY_PATH"
else
    echo "WARNING: CONDA_PREFIX not set after conda activate"
fi

# Fix for Frontier: GPFS /ccs/home compute node mounts do not support HDF5 POSIX byte-range
# locking. Without this, xr.open_dataset() on NetCDF-4 files fails with errno 524 on compute
# nodes. This env var is inherited by all srun child steps via SLURM's default --export=ALL.
export HDF5_USE_FILE_LOCKING=FALSE

# ===================================================================
# DIAGNOSTIC OUTPUT - Environment state after LD_LIBRARY_PATH fix
# ===================================================================
echo "=========================================="
echo "DIAGNOSTICS: Environment after LD_LIBRARY_PATH fix"
echo "=========================================="
echo "CONDA_PREFIX: ${CONDA_PREFIX:-<not set>}"
echo "CONDA_DEFAULT_ENV: ${CONDA_DEFAULT_ENV:-<not set>}"
echo ""
echo "LD_LIBRARY_PATH (line-by-line):"
echo "${LD_LIBRARY_PATH:-<not set>}" | tr ':' '\n' | sed 's/^/  /'
echo ""
echo "Python executable:"
which python
echo ""
echo "Checking for libproj.so.25 in conda env:"
if [ -n "${CONDA_PREFIX}" ]; then
    ls -la ${CONDA_PREFIX}/lib/libproj.so* 2>&1 || echo "  libproj.so* not found"
else
    echo "  CONDA_PREFIX not set, cannot check"
fi
echo ""
echo "Verification: Is conda lib in LD_LIBRARY_PATH?"
if [[ "${LD_LIBRARY_PATH}" == *"${CONDA_PREFIX}/lib"* ]]; then
    echo "  ✓ YES - ${CONDA_PREFIX}/lib is in LD_LIBRARY_PATH"
else
    echo "  ✗ NO - ${CONDA_PREFIX}/lib is NOT in LD_LIBRARY_PATH"
fi
echo "=========================================="
echo ""
"""

        # Build GPU directive if needed
        # Check if any simulation uses GPUs (handles sensitivity analysis)
        n_gpus_per_sim = sim_resources["n_gpus"]
        gpu_directive = ""
        gpu_calculation = ""
        gpu_cli_arg = ""

        if n_gpus_per_sim > 0:
            # Per-node GPU topology for the sbatch --gres header.
            # Prefer cfg_hpc_system.partitions[hpc_ensemble_partition].gpus_per_node;
            # else 0 (no legacy fallback). The `> 0` guard
            # preserves the original assert's intent (GPUs requested ⇒ a positive
            # per-node count is required) — _resolve_gpus_per_node resolves an
            # absent value to 0, which is a misconfiguration in the GPU branch.
            gpus_per_node = self._resolve_gpus_per_node(self.cfg_analysis.hpc_ensemble_partition)
            assert isinstance(gpus_per_node, int) and gpus_per_node > 0, (
                "hpc_gpus_per_node required when using GPUs in 1_job_many_srun_tasks mode"
            )
            # --gres/--gpus-per-node are per-node, SLURM will multiply by --nodes automatically
            gpu_hardware = self._resolve_gpu_hardware(self.cfg_analysis.hpc_ensemble_partition)
            if gpu_hardware:
                gpu_directive = f"#SBATCH --gres=gpu:{gpu_hardware}:{gpus_per_node}\n"
            else:
                gpu_directive = f"#SBATCH --gres=gpu:{gpus_per_node}\n"
            # Calculate total GPUs dynamically in bash script
            gpu_calculation = f"\n# Calculate total GPUs from SLURM allocation\nTOTAL_GPUS=$((SLURM_JOB_NUM_NODES * {gpus_per_node}))\n"  # noqa: E501
            gpu_cli_arg = " --resources gpu=$TOTAL_GPUS"

        # Combine cfg_analysis.additional_SBATCH_params (config-level baseline)
        # with extra_sbatch_args (runtime override). Runtime args are appended
        # AFTER config args so SLURM's last-directive-wins semantics let
        # runtime values shadow config values per flag without parser logic
        # for the actual override mechanism.
        #
        # Override detection (transparency side-channel): when extra_sbatch_args
        # contains a flag that matches a config-derived directive — either an
        # always-emitted directive (--partition / --account / --nodes / --gres /
        # --time / --output / --error / --job-name / --exclusive) emitted in
        # the script template below, or a flag in
        # cfg_analysis.additional_SBATCH_params — an INFO
        # "[extra_sbatch_args] OVERRIDE" message is printed naming the flag,
        # the origin of the original value, and the new runtime value. The
        # merge itself remains a plain append; the print is a side-channel
        # surfacing that lets users confirm what their runtime override
        # actually does. Emitted only when `extra_sbatch_args` is non-empty.
        combined_sbatch_params: list[str] = []
        if self.cfg_analysis.additional_SBATCH_params:
            combined_sbatch_params.extend(self.cfg_analysis.additional_SBATCH_params)
        if extra_sbatch_args:
            config_emitted_directives: dict[str, tuple[str, str]] = {
                "--job-name": ("hardcoded in script template", "triton_workflow"),
                "--partition": (
                    "cfg_analysis.hpc_ensemble_partition",
                    str(self.cfg_analysis.hpc_ensemble_partition),
                ),
                "--account": (
                    "cfg_hpc_system.default_account (or cfg_analysis.hpc_account)",
                    str(self._resolve_account()),
                ),
                "--nodes": (
                    "cfg_analysis.hpc_total_nodes (or override_hpc_total_nodes runtime kwarg)",
                    str(total_nodes),
                ),
                "--exclusive": ("hardcoded in script template", ""),
                "--time": (
                    "cfg_analysis.hpc_total_job_duration_min",
                    estimated_time,
                ),
                "--output": (
                    "computed from analysis_paths.analysis_log_directory",
                    f"{batch_log_path}/workflow_*_%j.out",
                ),
                "--error": (
                    "computed from analysis_paths.analysis_log_directory",
                    f"{batch_log_path}/workflow_*_%j.out",
                ),
            }
            if gpu_directive:
                gres_value = gpu_directive.replace("#SBATCH ", "").strip()
                config_emitted_directives["--gres"] = (
                    "cfg_hpc_system.partitions[hpc_ensemble_partition].gpus_per_node "
                    "(or cfg_analysis.hpc_gpus_per_node) + cfg_system.gpu_hardware",
                    gres_value,
                )
            for cfg_arg in self.cfg_analysis.additional_SBATCH_params or []:
                cfg_flag = cfg_arg.split("=", 1)[0].split(" ", 1)[0].strip()
                config_emitted_directives[cfg_flag] = (
                    "cfg_analysis.additional_SBATCH_params",
                    cfg_arg,
                )
            for runtime_arg in extra_sbatch_args:
                runtime_flag = runtime_arg.split("=", 1)[0].split(" ", 1)[0].strip()
                if runtime_flag in config_emitted_directives:
                    origin, original = config_emitted_directives[runtime_flag]
                    print(
                        f"[extra_sbatch_args] OVERRIDE: '{runtime_flag}' "
                        f"was '{original}' (from {origin}), "
                        f"now '{runtime_arg}' (from extra_sbatch_args runtime kwarg)",
                        flush=True,
                    )
            combined_sbatch_params.extend(extra_sbatch_args)
        additional_sbatch_args = ""
        if combined_sbatch_params:
            additional_sbatch_args = "#SBATCH "
            additional_sbatch_args += "\n#SBATCH ".join(combined_sbatch_params)

        script_content = f"""#!/bin/bash
#SBATCH --job-name=triton_workflow
#SBATCH --partition={self.cfg_analysis.hpc_ensemble_partition}
#SBATCH --account={self._resolve_account()}
#SBATCH --nodes={total_nodes}
#SBATCH --exclusive
{gpu_directive}#SBATCH --time={estimated_time}
#SBATCH --output={str(batch_log_path)}/workflow_{ut.current_datetime_string(filepath_friendly=True)}_%j.out
#SBATCH --error={str(batch_log_path)}/workflow_{ut.current_datetime_string(filepath_friendly=True)}_%j.out
{additional_sbatch_args}

module purge

# Load required modules
{module_load_cmd}

{conda_init_cmd}

# Calculate total CPUs dynamically from SLURM allocation
if [ -z "$SLURM_CPUS_ON_NODE" ]; then
    echo "ERROR: SLURM_CPUS_ON_NODE not set. Cannot determine CPU allocation."
    exit 1
fi
TOTAL_CPUS=$((SLURM_CPUS_ON_NODE * SLURM_JOB_NUM_NODES))
{gpu_calculation}
# Run Snakemake with dynamic resource limits
${{CONDA_PREFIX}}/bin/python -m snakemake \\
    --profile {config_dir} --snakefile {snakefile_path} \\
    --cores $TOTAL_CPUS{gpu_cli_arg}
"""

        script_path = self.analysis_paths.analysis_dir / "run_workflow_1job.sh"
        script_path.write_text(script_content)
        script_path.chmod(0o755)

        return script_path

    def run_snakemake_local(
        self,
        snakefile_path: Path,
        verbose: bool = True,
        dry_run: bool = False,
    ) -> dict:
        """
        Run Snakemake workflow on local machine.

        Parameters
        ----------
        snakefile_path : Path
            Path to the Snakefile
        verbose : bool
            If True, print progress messages
        dry_run : bool
            If True, perform a Snakemake dry run only

        Returns
        -------
        dict
            Status dictionary
        """
        try:
            if verbose:
                print(
                    "[Snakemake] Running workflow locally with Snakemake",
                    flush=True,
                )
                if dry_run:
                    print(
                        "[Snakemake] DRY RUN",
                        flush=True,
                    )

            # Generate and write dynamic config
            config = self.generate_snakemake_config(mode="local")
            config_dir = self.write_snakemake_config(config, mode="local")

            if verbose:
                print(f"[Snakemake] Using dynamic config from: {config_dir}", flush=True)

            # Create log directory and file for Snakemake output
            logs_dir = self.analysis_paths.analysis_log_directory
            logs_dir.mkdir(parents=True, exist_ok=True)
            logfile_name = "snakemake_master_dry_run.log" if dry_run else "snakemake_master.log"
            snakemake_logfile = logs_dir / logfile_name

            if verbose:
                print(
                    f"[Snakemake] Snakemake output will be logged to: {snakemake_logfile}",
                    flush=True,
                )

            cmd_args = self._get_snakemake_base_cmd() + [
                "--profile",
                str(config_dir),
                "--snakefile",
                str(snakefile_path),
            ]

            # Explicitly pass --cores for multicore local runs
            # (ensures CLI-level cores setting when profile behavior varies)
            local_cores = self.cfg_analysis.local_cpu_cores_for_workflow
            assert isinstance(local_cores, int), "local_cpu_cores_for_workflow must be specified for local runs"
            if local_cores > 1:
                cmd_args.extend(["--cores", str(local_cores)])

            # Add dry-run flag last
            if dry_run:
                cmd_args.append("--dry-run")

            # Diagnostic flags from SnakemakeDiagnostics: --verbose is opt-in
            # per call. The reason
            # intent folds into --verbose because snakemake 8+ removed the
            # standalone --reason flag and now auto-emits per-job rerun
            # reasons whenever --verbose is set.
            diag = getattr(self, "_active_snakemake_diagnostics", SnakemakeDiagnostics())
            if diag.emit_verbose:
                cmd_args.append("--verbose")
            if diag.log_path is not None:
                snakemake_logfile = Path(diag.log_path)
                snakemake_logfile.parent.mkdir(parents=True, exist_ok=True)

            # Pre-Snakemake guards: lock check + at-most-once reconciliation
            # (reconciliation skipped on dry runs; see helper docstring).
            self._pre_snakemake_invocation_guards(snakefile_path, dry_run=dry_run, verbose=verbose)

            with open(snakemake_logfile, "w") as log_f:
                result = subprocess.run(
                    cmd_args,
                    cwd=str(self.analysis_paths.analysis_dir),
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
            if verbose:
                cmd = " ".join(cmd_args)
                print(f"[Snakemake] command: \n     {cmd}")

            return local_snakemake_run_result(result.returncode, snakemake_logfile, snakefile_path, verbose=verbose)

        except Exception as e:
            error_msg = f"Failed to run Snakemake: {str(e)}"
            if verbose:
                print(f"[Snakemake] EXCEPTION: {error_msg}", flush=True)
            return {
                "success": False,
                "mode": "local",
                "snakefile_path": snakefile_path,
                "job_id": None,
                "message": error_msg,
                "snakemake_logfile": snakemake_logfile,
            }

    def _validate_single_job_dry_run(
        self,
        snakefile_path: Path,
        analysis: "TRITONSWMM_analysis",
        verbose: bool = True,
        override_hpc_total_nodes: int | None = None,
    ) -> dict:
        """
        Perform dry-run validation for 1_job_many_srun_tasks mode.

        Computes expected resource allocations and validates the workflow DAG
        using the same CLI arguments that will be used in the SBATCH script.

        Parameters
        ----------
        snakefile_path : Path
            Path to the Snakefile
        analysis : TRITONSWMM_analysis
            The analysis object (regular or master sensitivity analysis)
        verbose : bool
            If True, print progress messages
        override_hpc_total_nodes : int | None
            If provided, overrides cfg_analysis.hpc_total_nodes for the CPU budget
            calculation. Must match the value passed to _generate_single_job_submission_script.

        Returns
        -------
        dict
            Status dictionary with 'success' and 'mode' keys
        """
        # Compute expected resources to match SBATCH script (--cores $TOTAL_CPUS)
        hpc_cpus_per_node = getattr(analysis.cfg_analysis, "hpc_cpus_per_node", None)
        hpc_total_nodes = (
            override_hpc_total_nodes
            if override_hpc_total_nodes is not None
            else getattr(analysis.cfg_analysis, "hpc_total_nodes", None)
        )
        if not isinstance(hpc_cpus_per_node, int) or not isinstance(hpc_total_nodes, int):
            if verbose:
                print(
                    "[Snakemake] Skipping single-job dry-run validation: "
                    "hpc_cpus_per_node or hpc_total_nodes missing in config",
                    flush=True,
                )
            return {
                "success": True,
                "mode": "single_job",
                "snakefile_path": snakefile_path,
                "job_id": None,
                "message": "Dry run skipped (missing hpc_cpus_per_node or hpc_total_nodes)",
            }

        expected_total_cpus = hpc_cpus_per_node * hpc_total_nodes

        # Temporarily align local dry-run cores with expected SLURM allocation.
        # This keeps run_snakemake_local config-driven while validating the DAG
        # under expected single-job CPU availability.
        original_local_cores = analysis.cfg_analysis.local_cpu_cores_for_workflow
        analysis.cfg_analysis.local_cpu_cores_for_workflow = expected_total_cpus
        try:
            dry_run_result = self.run_snakemake_local(
                snakefile_path=snakefile_path,
                verbose=verbose,
                dry_run=True,
            )
        finally:
            analysis.cfg_analysis.local_cpu_cores_for_workflow = original_local_cores

        _raise_if_dry_run_failed(dry_run_result, phase="single_job")

        # Override mode to indicate intended execution context
        dry_run_result["mode"] = "single_job"
        return dry_run_result

    # TODO - since we are unlikely to run models as detached processes, this and all calls to it can probably be deleted
    def _run_snakemake_slurm_detached(
        self,
        snakefile_path: Path,
        verbose: bool = True,
        wait_for_completion: bool = False,
        dry_run: bool = False,
    ) -> dict:
        """
        Run Snakemake workflow on SLURM HPC system.

        Parameters
        ----------
        snakefile_path : Path
            Path to the Snakefile
        verbose : bool
            If True, print progress messages
        wait_for_completion : bool
            If True, block and wait for workflow completion. If False (default),
            return immediately after submission (non-blocking).
        dry_run : bool
            If True, perform a Snakemake dry run only

        Returns
        -------
        dict
            Status dictionary with keys:
            - success: bool - Did submission succeed?
            - mode: str - "slurm"
            - snakefile_path: Path - Path to Snakefile
            - job_id: str | None - Always None (job ID not extracted)
            - message: str - Status message
            - process: Popen - Process object
            - wait_for_completion: bool - Whether we waited
            - completed: bool - True only if wait_for_completion=True and job finished
            - completion_status: str | None - "success"/"failed" (only if waited)
            - snakemake_logfile: Path - Path to snakemake output log
        """
        try:
            if verbose:
                print(
                    "[Snakemake] Running workflow on SLURM with Snakemake",
                    flush=True,
                )
                if dry_run:
                    print(
                        "[Snakemake] DRY RUN",
                        flush=True,
                    )

            # Generate and write dynamic config
            config = self.generate_snakemake_config(mode="slurm")
            config_dir = self.write_snakemake_config(config, mode="slurm")

            if verbose:
                print(f"[Snakemake] Using config from: {config_dir}", flush=True)

            # Create log directory and file for Snakemake output
            logs_dir = self.analysis_paths.analysis_log_directory
            logs_dir.mkdir(parents=True, exist_ok=True)
            logfile_name = "snakemake_master_dry_run.log" if dry_run else "snakemake_master.log"
            snakemake_logfile = logs_dir / logfile_name

            # Create SLURM efficiency report directory and set timestamped filename
            import hhemt.utils as ut

            efficiency_report_dir = logs_dir / "slurm_efficiency_report"
            efficiency_report_dir.mkdir(parents=True, exist_ok=True)
            efficiency_report_filename = (
                f"slurm_efficiency_report_{ut.current_datetime_string(filepath_friendly=True)}.csv"
            )
            efficiency_report_path = efficiency_report_dir / efficiency_report_filename

            if verbose:
                print(
                    f"[Snakemake] Snakemake output will be logged to: {snakemake_logfile}",
                    flush=True,
                )
                print(
                    f"[Snakemake] SLURM efficiency report will be written to: {efficiency_report_path}",
                    flush=True,
                )

            cmd_args = self._get_snakemake_base_cmd() + [
                "--profile",
                str(config_dir),
                "--snakefile",
                str(snakefile_path),
                "--executor",
                "slurm",
                "--printshellcmds",
                "--slurm-efficiency-report",
                "--slurm-efficiency-report-path",
                str(efficiency_report_path),
            ]
            if dry_run:
                cmd_args.append("--dry-run")
            if verbose:
                cmd_args.append("--verbose")

            # Diagnostic flags from SnakemakeDiagnostics. --verbose may
            # already be appended above when the function's `verbose` kwarg
            # is True; snakemake accepts duplicate flags idempotently. The
            # standalone --reason flag was removed in snakemake 8; the reason
            # intent folds into --verbose via SnakemakeDiagnostics.emit_verbose.
            diag = getattr(self, "_active_snakemake_diagnostics", SnakemakeDiagnostics())
            if diag.emit_verbose and not verbose:
                cmd_args.append("--verbose")
            if diag.log_path is not None:
                snakemake_logfile = Path(diag.log_path)
                snakemake_logfile.parent.mkdir(parents=True, exist_ok=True)

            with open(snakemake_logfile, "w") as log_f:
                proc = subprocess.Popen(
                    cmd_args,
                    cwd=str(self.analysis_paths.analysis_dir),
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

            if not wait_for_completion:
                if verbose:
                    print(
                        f"[Snakemake] Workflow submitted to background (PID: {proc.pid})",
                        flush=True,
                    )
                    print(
                        f"[Snakemake] Monitor progress with: tail -f {snakemake_logfile}",
                        flush=True,
                    )
                return {
                    "success": True,
                    "mode": "slurm",
                    "snakefile_path": snakefile_path,
                    "job_id": None,
                    "message": "Workflow submitted to background",
                    "process": proc,
                    "wait_for_completion": False,
                    "completed": False,
                    "completion_status": None,
                    "snakemake_logfile": snakemake_logfile,
                }

            if verbose:
                print("[Snakemake] Waiting for workflow completion...", flush=True)
            proc.wait()
            success = proc.returncode == 0
            completion_status = "success" if success else "failed"

            if verbose:
                print(
                    f"[Snakemake] Workflow completed with status: {completion_status}",
                    flush=True,
                )
                print(
                    f"[Snakemake] Full output available in: {snakemake_logfile}",
                    flush=True,
                )

            return {
                "success": success,
                "mode": "slurm",
                "snakefile_path": snakefile_path,
                "job_id": None,
                "message": f"Workflow completed with status: {completion_status}",
                "process": proc,
                "wait_for_completion": True,
                "completed": True,
                "completion_status": completion_status,
                "snakemake_logfile": snakemake_logfile,
            }

        except Exception as e:
            error_msg = f"Failed to submit workflow: {str(e)}"
            if verbose:
                print(f"[Snakemake] EXCEPTION: {error_msg}", flush=True)
            return {
                "success": False,
                "mode": "slurm",
                "snakefile_path": snakefile_path,
                "job_id": None,
                "message": error_msg,
                "process": None,
                "wait_for_completion": wait_for_completion,
                "completed": False,
                "completion_status": None,
                "snakemake_logfile": None,
            }

    def _validate_batch_job_dry_run(
        self,
        snakefile_path: Path,
        verbose: bool = True,
    ) -> dict:
        """
        Perform a dry-run validation for batch_job mode using the SLURM profile.

        This validates the Snakemake DAG/resources before submitting the
        orchestration SBATCH job.

        Parameters
        ----------
        snakefile_path : Path
            Path to the Snakefile
        verbose : bool
            If True, print progress messages

        Returns
        -------
        dict
            Dry-run status dictionary
        """
        try:
            if verbose:
                print(
                    "[Snakemake] Running batch_job dry-run validation",
                    flush=True,
                )

            config = self.generate_snakemake_config(mode="slurm")
            config_dir = self.write_snakemake_config(config, mode="slurm")

            logs_dir = self.analysis_paths.analysis_log_directory
            logs_dir.mkdir(parents=True, exist_ok=True)
            snakemake_logfile = logs_dir / "snakemake_master_dry_run.log"

            # Create SLURM efficiency report directory for dry run validation
            import hhemt.utils as ut

            efficiency_report_dir = logs_dir / "slurm_efficiency_report"
            efficiency_report_dir.mkdir(parents=True, exist_ok=True)
            efficiency_report_filename = (
                f"slurm_efficiency_report_dry_run_{ut.current_datetime_string(filepath_friendly=True)}.csv"
            )
            efficiency_report_path = efficiency_report_dir / efficiency_report_filename

            cmd_args = self._get_snakemake_base_cmd() + [
                "--profile",
                str(config_dir),
                "--snakefile",
                str(snakefile_path),
                "--executor",
                "slurm",
                "--printshellcmds",
                "--slurm-efficiency-report",
                "--slurm-efficiency-report-path",
                str(efficiency_report_path),
                "--dry-run",
            ]
            if verbose:
                cmd_args.append("--verbose")

            diag = getattr(self, "_active_snakemake_diagnostics", SnakemakeDiagnostics())
            if diag.emit_verbose and not verbose:
                cmd_args.append("--verbose")
            if diag.log_path is not None:
                snakemake_logfile = Path(diag.log_path)
                snakemake_logfile.parent.mkdir(parents=True, exist_ok=True)

            with open(snakemake_logfile, "w") as log_f:
                result = subprocess.run(
                    cmd_args,
                    cwd=str(self.analysis_paths.analysis_dir),
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )

            if result.returncode != 0:
                error_msg = f"Snakemake batch_job dry run failed. See logs for {snakefile_path.parent}"
                if verbose:
                    print(f"[Snakemake] ERROR: {error_msg}", flush=True)
                return {
                    "success": False,
                    "mode": "batch_job",
                    "snakefile_path": snakefile_path,
                    "job_id": None,
                    "message": error_msg,
                    "snakemake_logfile": snakemake_logfile,
                }

            if verbose:
                print("[Snakemake] Batch-job dry run completed successfully", flush=True)

            return {
                "success": True,
                "mode": "batch_job",
                "snakefile_path": snakefile_path,
                "job_id": None,
                "message": "Batch-job dry run completed successfully",
                "snakemake_logfile": snakemake_logfile,
            }

        except Exception as e:
            error_msg = f"Failed to run batch-job dry run: {str(e)}"
            if verbose:
                print(f"[Snakemake] EXCEPTION: {error_msg}", flush=True)
            return {
                "success": False,
                "mode": "batch_job",
                "snakefile_path": snakefile_path,
                "job_id": None,
                "message": error_msg,
                "snakemake_logfile": None,
            }

    def _wait_for_slurm_job_completion(
        self,
        job_id: str,
        poll_interval: int = 1,
        timeout: int | None = None,
        verbose: bool = True,
    ) -> dict:
        """
        Wait for SLURM job to complete by polling job status.

        Uses squeue for active jobs and sacct for completed jobs.

        Parameters
        ----------
        job_id : str
            SLURM job ID to monitor
        poll_interval : int, default=1
            Seconds between status checks
        timeout : int | None, default=None
            Maximum seconds to wait (None = indefinite)
        verbose : bool, default=True
            Print status updates

        Returns
        -------
        dict
            Job completion info:
            - completed: bool - True if job finished successfully
            - state: str - SLURM job state (COMPLETED, FAILED, etc.)
            - exit_code: int | None - Job exit code
            - message: str - Human-readable status
        """
        import time

        start_time = time.time()
        last_state = None

        if verbose:
            print(f"[Snakemake] Waiting for SLURM job {job_id} to complete...", flush=True)

        while True:
            # Check timeout
            if timeout and (time.time() - start_time) > timeout:
                msg = f"Job {job_id} timed out after {timeout}s"
                if verbose:
                    print(f"[Snakemake] ERROR: {msg}", flush=True)
                return {
                    "completed": False,
                    "state": "TIMEOUT",
                    "exit_code": None,
                    "message": msg,
                }

            # Query squeue for running/pending jobs
            result = subprocess.run(
                ["squeue", "-j", job_id, "-h", "-o", "%T"],
                capture_output=True,
                text=True,
            )

            if result.returncode == 0 and result.stdout.strip():
                state = result.stdout.strip()

                # Print status update if changed
                if verbose and state != last_state:
                    elapsed = int(time.time() - start_time)
                    print(
                        f"[Snakemake] [{elapsed}s] Job {job_id}: {state}",
                        flush=True,
                    )
                    last_state = state

                if state in ["PENDING", "RUNNING", "CONFIGURING", "COMPLETING"]:
                    time.sleep(poll_interval)
                    continue

            # Job not in squeue - check sacct for completion
            result = subprocess.run(
                ["sacct", "-j", job_id, "-n", "-X", "-o", "State,ExitCode"],
                capture_output=True,
                text=True,
            )

            if result.returncode == 0 and result.stdout.strip():
                parts = result.stdout.strip().split()
                state = parts[0]
                exit_code_str = parts[1] if len(parts) > 1 else "0:0"
                exit_code = int(exit_code_str.split(":")[0])

                completed = state == "COMPLETED" and exit_code == 0

                if verbose:
                    elapsed = int(time.time() - start_time)
                    status = "✓" if completed else "✗"
                    print(
                        f"[Snakemake] [{elapsed}s] Job {job_id}: {state} {status}",
                        flush=True,
                    )

                return {
                    "completed": completed,
                    "state": state,
                    "exit_code": exit_code,
                    "message": f"Job {job_id} {state} (exit {exit_code})",
                }

            # Job not found yet - might be starting up
            time.sleep(poll_interval)

    def _submit_single_job_workflow(
        self,
        snakefile_path: Path,
        wait_for_completion: bool = False,
        verbose: bool = True,
        override_hpc_total_nodes: int | None = None,
        extra_sbatch_args: list[str] | None = None,
        *,
        on_launch: "Callable[[str | None], None] | None" = None,
    ) -> dict:
        """
        Submit workflow as a single SLURM batch job.

        This method generates a batch script that submits a single SLURM job
        which runs Snakemake inside the allocation using the single_job profile.
        Each simulation is then launched via srun within that allocation.

        Parameters
        ----------
        snakefile_path : Path
            Path to the Snakefile
        wait_for_completion : bool, default=False
            If True, wait for job completion
        verbose : bool, default=True
            If True, print progress messages
        override_hpc_total_nodes : int | None
            If provided, overrides cfg_analysis.hpc_total_nodes for this submission
            without mutating the config object. Only valid for 1_job_many_srun_tasks mode.
        extra_sbatch_args : list[str] | None
            Optional list of additional SBATCH directive strings appended to the
            generated run_workflow_1job.sh script after every other source of
            #SBATCH directives — both the always-emitted directives derived from
            cfg_analysis fields (--partition, --account, --nodes, --gres, --time,
            --output, --error) and the directives in
            cfg_analysis.additional_SBATCH_params. Any flag in extra_sbatch_args
            that matches a flag emitted earlier in the script WILL OVERRIDE the
            config-derived value via SLURM's last-directive-wins parser
            semantics. When such an override is detected, an informational
            "[extra_sbatch_args] OVERRIDE: ..." message is printed naming the
            flag, the origin of the original value (e.g.
            cfg_analysis.hpc_ensemble_partition), and the new runtime value.

        Returns
        -------
        dict
            Status dictionary with keys:
            - success: bool
            - mode: str ("single_job")
            - job_id: str | None
            - script_path: Path
            - message: str
            - completed: bool (only if wait_for_completion=True)
            - state: str (only if wait_for_completion=True)
            - exit_code: int | None (only if wait_for_completion=True)
        """
        try:
            if verbose:
                print(
                    "[Snakemake] Preparing single-job workflow submission",
                    flush=True,
                )

            # Pre-Snakemake guards: lock check + at-most-once reconciliation
            self._pre_snakemake_invocation_guards(snakefile_path, dry_run=False, verbose=verbose)

            # Generate single_job profile
            config = self.generate_snakemake_config(mode="single_job")
            config_dir = self.write_snakemake_config(config, mode="single_job")

            # Generate submission script
            script_path = self._generate_single_job_submission_script(
                snakefile_path,
                config_dir,
                override_hpc_total_nodes=override_hpc_total_nodes,
                extra_sbatch_args=extra_sbatch_args,
            )

            if verbose:
                print(
                    f"[Snakemake] Generated submission script: {script_path}",
                    flush=True,
                )

            # Submit with sbatch
            if verbose:
                print(f"[Snakemake] Submitting with sbatch: {script_path}", flush=True)

            result = subprocess.run(
                ["sbatch", str(script_path)],
                capture_output=True,
                text=True,
                cwd=str(self.analysis_paths.analysis_dir),
            )

            # Parse job ID from sbatch output
            job_id = None
            if result.returncode == 0 and result.stdout:
                # sbatch output typically: "Submitted batch job 12345"
                parts = result.stdout.strip().split()
                if len(parts) >= 4 and parts[0] == "Submitted":
                    job_id = parts[-1]

            if result.returncode != 0:
                error_msg = f"sbatch submission failed: {result.stderr}"
                if verbose:
                    print(f"[Snakemake] ERROR: {error_msg}", flush=True)
                return {
                    "success": False,
                    "mode": "single_job",
                    "job_id": None,
                    "script_path": script_path,
                    "message": error_msg,
                }

            if verbose:
                print(
                    f"[Snakemake] Single-job workflow submitted successfully (Job ID: {job_id})",
                    flush=True,
                )

            # Base result
            result_dict = {
                "success": True,
                "mode": "single_job",
                "job_id": job_id,
                "script_path": script_path,
                "message": f"Single-job workflow submitted (Job ID: {job_id})",
            }

            # PENDING-recovery record (_queued/ sentinels) -- see the sibling note in
            # _submit_tmux_workflow. Written at launch-success, before the optional
            # blocking wait, because the caller's post-return site cannot distinguish
            # submission-success from completion-success and is never reached at all
            # when the driver dies mid-wait. toolkit-owns-sbatch => the allocation
            # jobid is recorded so the wait-runner's in-loop liveness probe has
            # a job to probe.
            if on_launch is not None:
                on_launch(job_id)

            # Persist orchestrator identity so a live single-job driver is
            # detectable by the reprocess orchestration-liveness gate. Mirrors the
            # session persistence in _submit_tmux_workflow.
            if job_id:
                self.analysis.log.orchestrator_slurm_jobid.set(job_id)
                self.analysis.log.workflow_submission_mode.set("1_job_many_srun_tasks")
                self.analysis.log.workflow_submission_time.set(datetime.datetime.now().isoformat())
                self.analysis.log.workflow_submission_node.set(socket.gethostname())

            # Wait for completion if requested
            if wait_for_completion:
                if job_id:
                    completion_info = self._wait_for_slurm_job_completion(
                        job_id=job_id,
                        timeout=None,
                        verbose=verbose,
                    )

                    result_dict.update(completion_info)
                    result_dict["success"] = completion_info["completed"]
                else:
                    if verbose:
                        print(
                            "[Snakemake] ERROR: Failed to parse job ID for wait",
                            flush=True,
                        )
                    result_dict["success"] = False
                    result_dict["completed"] = False
                    result_dict["message"] = "Failed to parse job ID"

            return result_dict

        except Exception as e:
            error_msg = f"Failed to submit single-job workflow: {str(e)}"
            if verbose:
                print(f"[Snakemake] EXCEPTION: {error_msg}", flush=True)
            return {
                "success": False,
                "mode": "single_job",
                "job_id": None,
                "script_path": None,
                "message": error_msg,
            }

    def _deprecated_submit_batch_job_workflow(
        self,
        snakefile_path: Path,
        wait_for_completion: bool = False,
        verbose: bool = True,
    ) -> dict:
        """
        DEPRECATED: Submit Snakemake workflow as an SLURM sbatch orchestration job.

        **WARNING**: This method runs Snakemake inside an sbatch job, which causes
        orphaned worker jobs when the orchestrator is canceled. This approach is
        deprecated in favor of tmux-based orchestration.

        This method is kept for backward compatibility but should not be used.
        The batch_job mode now uses _submit_tmux_workflow() instead.

        Parameters
        ----------
        snakefile_path : Path
            Path to the generated Snakefile
        wait_for_completion : bool, default=False
            If True, block until orchestration job completes
        verbose : bool, default=True
            Print progress messages

        Returns
        -------
        dict
            Status dictionary with keys:
            - success: bool
            - mode: str ("batch_job")
            - job_id: str | None
            - script_path: Path | None
            - message: str
            - completed/state/exit_code when wait_for_completion=True
        """
        import warnings

        warnings.warn(
            "The sbatch orchestrator approach is deprecated due to orphaned job issues. "
            "This method should not be called directly. batch_job mode now uses tmux orchestration.",
            DeprecationWarning,
            stacklevel=2,
        )

        try:
            if verbose:
                print(
                    "[Snakemake] Preparing batch_job orchestration submission",
                    flush=True,
                )

            # Build and write slurm profile used by the orchestration job
            config = self.generate_snakemake_config(mode="slurm")
            config_dir = self.write_snakemake_config(config, mode="slurm")

            # Long-duration walltime for orchestration job
            job_time = self.cfg_analysis.hpc_total_job_duration_min
            assert isinstance(job_time, int), "hpc_total_job_duration_min required for multi_sim_run_method='batch_job'"

            hours = job_time // 60
            minutes = job_time % 60
            estimated_time = f"{hours:02d}:{minutes:02d}:00"

            # Lightweight orchestration resources (single-core process)
            mem_mb = self.cfg_analysis.mem_gb_per_cpu * 1000
            orchestration_partition = (
                self.cfg_analysis.hpc_setup_and_analysis_processing_partition
                or self.cfg_analysis.hpc_ensemble_partition
            )

            if orchestration_partition is None:
                raise ValueError(
                    "Either hpc_setup_and_analysis_processing_partition or "
                    "hpc_ensemble_partition must be set for batch_job orchestration"
                )

            # Logs for sbatch script stdout/stderr
            import hhemt.utils as ut

            batch_log_path = self.analysis.analysis_paths.analysis_log_directory / "_slurm_logs"
            batch_log_path.mkdir(exist_ok=True, parents=True)

            additional_sbatch_args = ""
            if self.cfg_analysis.additional_SBATCH_params:
                additional_sbatch_args = "#SBATCH "
                additional_sbatch_args += "\n#SBATCH ".join(self.cfg_analysis.additional_SBATCH_params)

            modules = self._resolve_additional_modules()
            module_load_cmd = ""
            if modules:
                module_load_cmd = f"module load {modules}"

            # Conda initialization for non-interactive SLURM shell
            conda_init_cmd = """
# Initialize conda for non-interactive shell
if [ -n "${CONDA_EXE}" ]; then
    eval "$(${CONDA_EXE} shell.bash hook)"
elif [ -n "${CONDA_PREFIX}" ] && [ -f "${CONDA_PREFIX}/../etc/profile.d/conda.sh" ]; then
    source "${CONDA_PREFIX}/../etc/profile.d/conda.sh"
else
    echo "ERROR: Cannot find conda initialization. CONDA_EXE and CONDA_PREFIX are both unset."
    exit 1
fi

conda activate hhemt

# Ensure conda libs are discoverable (important on some HPC systems)
if [ -n "${CONDA_PREFIX}" ]; then
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"
fi

# Diagnostics: confirm activation and Snakemake availability
echo "=========================================="
echo "DIAGNOSTICS: Conda activation + Snakemake"
echo "=========================================="
echo "CONDA_PREFIX: ${CONDA_PREFIX:-<not set>}"
echo "CONDA_DEFAULT_ENV: ${CONDA_DEFAULT_ENV:-<not set>}"
echo "Python (PATH): $(which python)"
echo "PATH (head):"
echo "${PATH}" | tr ':' '\n' | head -n 10 | sed 's/^/  /'
echo "=========================================="
"""

            account_directive = ""
            _account = self._resolve_account()
            if _account:
                account_directive = f"#SBATCH --account={_account}\n"

            # Create SLURM efficiency report directory and set timestamped filename
            efficiency_report_dir = self.analysis.analysis_paths.analysis_log_directory / "slurm_efficiency_report"
            efficiency_report_dir.mkdir(parents=True, exist_ok=True)
            efficiency_report_filename = (
                f"slurm_efficiency_report_{ut.current_datetime_string(filepath_friendly=True)}.csv"
            )
            efficiency_report_path = efficiency_report_dir / efficiency_report_filename

            # The orchestration job runs snakemake; snakemake then submits worker jobs via executor=slurm
            script_content = f"""#!/bin/bash
#SBATCH --job-name={self.cfg_analysis.analysis_id}_orchestrator
#SBATCH --partition={orchestration_partition}
{account_directive}#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem={mem_mb}
#SBATCH --time={estimated_time}
#SBATCH --output={str(batch_log_path)}/workflow_batch_{ut.current_datetime_string(filepath_friendly=True)}_%j.out
#SBATCH --error={str(batch_log_path)}/workflow_batch_{ut.current_datetime_string(filepath_friendly=True)}_%j.out
{additional_sbatch_args}


module purge
{module_load_cmd}

{conda_init_cmd}

${{CONDA_PREFIX}}/bin/python -V
${{CONDA_PREFIX}}/bin/python -m snakemake --version

# Capture Snakemake plugin stack versions and environment size for debugging.
mkdir -p {str(self.analysis_paths.analysis_log_directory)}
{{
    echo "captured: $(date -Iseconds)"
    echo "env_size_bytes: $(env | wc -c)"
    echo "path_length_chars: ${{#PATH}}"
    ${{CONDA_PREFIX}}/bin/python -m snakemake --version 2>/dev/null | sed 's/^/snakemake: /'
    ${{CONDA_PREFIX}}/bin/pip show \\
        snakemake-executor-plugin-slurm \\
        snakemake-executor-plugin-slurm-jobstep \\
        snakemake-interface-executor-plugins \\
        snakemake-interface-common \\
        2>/dev/null | grep -E "^(Name|Version):"
    ${{CONDA_PREFIX}}/bin/python --version 2>&1 | sed 's/^/python: /'
}} > {str(self.analysis_paths.analysis_log_directory)}/snakemake_versions.txt

# Trim PATH before launching Snakemake to prevent ARG_MAX overflow in scontrol calls.
SLURM_BIN=$(dirname "$(command -v scontrol 2>/dev/null || echo "/opt/slurm/current/bin/scontrol")")
# Default the BLAS/OpenMP thread counts to 1 for Snakemake (a user-exported value wins).
# They also reach every submitted job, because the SLURM executor plugin uses --export=ALL.
env PATH="${{CONDA_PREFIX}}/bin:${{SLURM_BIN}}:/usr/local/bin:/usr/bin:/usr/sbin:/bin" \\
    LD_LIBRARY_PATH="${{CONDA_PREFIX}}/lib" \\
    {_SNAKEMAKE_THREAD_GUARD_SHELL_ASSIGNMENTS} \\
    ${{CONDA_PREFIX}}/bin/python -m snakemake \\
    --profile {config_dir} \\
    --snakefile {snakefile_path} \\
    --executor slurm \\
    --printshellcmds \\
    --slurm-efficiency-report \\
    --slurm-efficiency-report-path {efficiency_report_path}
"""

            script_path = self.analysis_paths.analysis_dir / "run_workflow_batch_job.sh"
            script_path.write_text(script_content)
            script_path.chmod(0o755)

            if verbose:
                print(
                    f"[Snakemake] Generated batch orchestration script: {script_path}",
                    flush=True,
                )
                print(f"[Snakemake] Submitting with sbatch: {script_path}", flush=True)

            submit_result = subprocess.run(
                ["sbatch", str(script_path)],
                capture_output=True,
                text=True,
                cwd=str(self.analysis_paths.analysis_dir),
            )

            # Parse job id from: "Submitted batch job 12345"
            job_id = None
            if submit_result.returncode == 0 and submit_result.stdout:
                parts = submit_result.stdout.strip().split()
                if len(parts) >= 4 and parts[0] == "Submitted":
                    job_id = parts[-1]

                    # Persist job ID to analysis log (batch_job mode - deprecated)
                    import datetime

                    # Note: batch_job mode is deprecated; use tmux mode instead
                    self.analysis.log.workflow_submission_time.set(datetime.datetime.now().isoformat())
                    self.analysis.log.workflow_submission_mode.set("batch_job")

            if submit_result.returncode != 0:
                error_msg = f"sbatch submission failed: {submit_result.stderr}"
                if verbose:
                    print(f"[Snakemake] ERROR: {error_msg}", flush=True)
                return {
                    "success": False,
                    "mode": "batch_job",
                    "job_id": None,
                    "script_path": script_path,
                    "message": error_msg,
                }

            if verbose:
                print(
                    f"[Snakemake] Batch orchestration job submitted successfully (Job ID: {job_id})",
                    flush=True,
                )

            result_dict = {
                "success": True,
                "mode": "batch_job",
                "job_id": job_id,
                "script_path": script_path,
                "message": f"Batch orchestration workflow submitted (Job ID: {job_id})",
            }

            if wait_for_completion:
                if job_id:
                    completion_info = self._wait_for_slurm_job_completion(
                        job_id=job_id,
                        timeout=None,
                        verbose=verbose,
                    )
                    result_dict.update(completion_info)
                    result_dict["success"] = completion_info["completed"]
                else:
                    if verbose:
                        print(
                            "[Snakemake] ERROR: Failed to parse job ID for wait",
                            flush=True,
                        )
                    result_dict["success"] = False
                    result_dict["completed"] = False
                    result_dict["message"] = "Failed to parse job ID"

            return result_dict

        except Exception as e:
            error_msg = f"Failed to submit batch-job workflow: {str(e)}"
            if verbose:
                print(f"[Snakemake] EXCEPTION: {error_msg}", flush=True)
            return {
                "success": False,
                "mode": "batch_job",
                "job_id": None,
                "script_path": None,
                "message": error_msg,
            }

    @staticmethod
    def _resolve_reattach_node(
        submission_node: str,
        login_node: str | None,
        in_slurm: bool,
    ) -> str:
        """Resolve the host to name in tmux reattach/kill commands.

        The session is created by a LOCAL ``subprocess.run`` on the submitting host, so
        ``submission_node`` is the only machine that can ever hold it. ``login_node`` is a
        REACHABILITY hint for the case where the workflow is launched from a login node behind
        a round-robin alias and the auto-detected name is not the one an operator should ssh to.

        Inside a Slurm allocation that hint is always wrong: the session lives on the allocated
        compute node, so the true host wins. Outside one, the configured hint is preferred as
        before.
        """
        if in_slurm:
            return submission_node
        return login_node or submission_node

    # ---- SIF build: the build DAG hosted INSIDE this mode's detached driver ----
    sif_prestep: "tuple[Path, set[str], list[str], bool] | None" = None
    #   (Snakefile.sif, planned keys, [recheck argv-strings], no_wait) — set by
    #   TRITONSWMM_analysis._build_sifs_prestep under batch_job; None => byte-identical script.

    def _tmux_sif_prelude(self) -> str:
        """Shell lines prepended to the tmux orchestrator script: run the SIF build DAG, then the
        STRICT image re-check, and only then fall through to the experiment's snakemake. Empty
        when no pre-step is staged, so the emitted script is byte-identical to today's."""
        if self.sif_prestep is None:
            return ""
        from hhemt.sif.driver import driver_command

        snakefile, keys, recheck, no_wait = self.sif_prestep
        lines = [
            "# ---- SIF quest: build the images this experiment needs, re-check them, THEN submit ----",
            driver_command(snakefile, snakefile.parent, keys)
            + ' || { echo "SIF build DAG failed; NOT submitting the experiment"; exit 1; }',
        ]
        lines += [c + ' || { echo "SIF preflight failed after the build; NOT submitting"; exit 1; }' for c in recheck]
        if no_wait:
            lines.append('echo "--no-wait: images built and verified; the experiment was NOT submitted"; exit 0')
        return "\n".join(lines)

    def _submit_tmux_workflow(
        self,
        snakefile_path: Path,
        wait_for_completion: bool = False,
        verbose: bool = True,
        *,
        on_launch: "Callable[[str | None], None] | None" = None,
        adopted_token_count: int = 0,
    ) -> dict:
        """
        Submit Snakemake workflow in detached tmux session.

        This approach runs Snakemake on the login node in a persistent tmux session,
        avoiding the orphaned jobs problem with sbatch orchestration. Snakemake's
        SIGINT handler properly cancels all worker jobs when the session receives SIGINT.

        Parameters
        ----------
        snakefile_path : Path
            Path to the Snakefile
        wait_for_completion : bool
            If True, block until tmux session exits
        verbose : bool
            Print status messages

        Returns
        -------
        dict
            - success: bool
            - mode: str ("tmux")
            - session_name: str
            - snakemake_pid: int
            - message: str
        """
        try:
            # Build module load prefix for HPC systems
            module_load_prefix = self._get_module_load_prefix()

            # Check if tmux is available (with module load on HPC)
            tmux_check_cmd = f"{module_load_prefix}which tmux" if module_load_prefix else "which tmux"
            tmux_check = subprocess.run(
                ["bash", "-c", tmux_check_cmd],
                capture_output=True,
                text=True,
            )
            if tmux_check.returncode != 0:
                raise OSError(
                    "tmux is required for tmux workflow mode but not found in PATH. "
                    "Please install tmux or use multi_sim_run_method='local'."
                )

            # Pre-Snakemake guards: lock check + at-most-once reconciliation
            self._pre_snakemake_invocation_guards(snakefile_path, dry_run=False, verbose=verbose)

            # Generate unique session name
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            session_name = f"triton_swmm_{self.cfg_analysis.analysis_id}_{timestamp}"

            # Check if session already exists (with module load on HPC)
            has_session_cmd = f"{module_load_prefix}tmux has-session -t {session_name}"
            session_check = subprocess.run(
                ["bash", "-c", has_session_cmd],
                capture_output=True,
                text=True,
            )
            if session_check.returncode == 0:
                raise RuntimeError(
                    f"Tmux session '{session_name}' already exists. "
                    "Please check if another workflow is running or kill the session manually."
                )

            # Build Snakemake command with absolute paths
            config_dir = self.analysis_paths.analysis_dir / ".snakemake_profile" / "slurm"

            # Create SLURM efficiency report directory and set timestamped filename
            from hhemt import utils as ut

            efficiency_report_dir = self.analysis.analysis_paths.analysis_log_directory / "slurm_efficiency_report"
            efficiency_report_dir.mkdir(parents=True, exist_ok=True)
            efficiency_report_filename = (
                f"slurm_efficiency_report_{ut.current_datetime_string(filepath_friendly=True)}.csv"
            )
            efficiency_report_path = efficiency_report_dir / efficiency_report_filename

            # Build module load commands for inside tmux session (reuse the same modules)
            # This ensures the Snakemake process has access to required modules
            module_load_cmd = module_load_prefix.removesuffix(" && ") if module_load_prefix else ""

            # Build the full command that will run inside tmux
            # Write output to a timestamped log file for debugging
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            tmux_log = self.analysis_paths.analysis_log_directory / f"tmux_session_{timestamp}.log"

            # Create THE workflow script - this is what actually gets executed
            workflow_script = self.analysis_paths.analysis_dir / "run_workflow_tmux.sh"
            workflow_content = f"""#!/bin/bash
# TRITON-SWMM Tmux Workflow Script
# This is the ACTUAL script executed inside the tmux session
# Generated by TRITON-SWMM toolkit

{{
set -e  # Exit on error

echo "=== Tmux session started at $(date) ==="

# Load required modules (including tmux if needed)
{module_load_cmd}

echo "=== Modules loaded ==="

# Initialize conda
if [ -n "${{CONDA_EXE}}" ]; then
    eval "$(${{CONDA_EXE}} shell.bash hook)"
elif [ -n "${{CONDA_PREFIX}}" ] && [ -f "${{CONDA_PREFIX}}/../etc/profile.d/conda.sh" ]; then
    source "${{CONDA_PREFIX}}/../etc/profile.d/conda.sh"
else
    echo "ERROR: Cannot find conda initialization"
    exit 1
fi

echo "=== Conda initialized ==="

# Activate environment
conda activate hhemt

echo "=== Environment activated ==="

# Ensure conda libs are discoverable
if [ -n "${{CONDA_PREFIX}}" ]; then
    export LD_LIBRARY_PATH="${{CONDA_PREFIX}}/lib:${{LD_LIBRARY_PATH}}"
fi

# Diagnostics: confirm activation and Snakemake availability
echo "=========================================="
echo "DIAGNOSTICS: Conda activation + Snakemake"
echo "=========================================="
echo "CONDA_PREFIX: ${{CONDA_PREFIX:-<not set>}}"
echo "CONDA_DEFAULT_ENV: ${{CONDA_DEFAULT_ENV:-<not set>}}"
echo "Python (PATH): $(which python)"
echo "Python (conda): ${{CONDA_PREFIX}}/bin/python"
echo "PATH (head):"
echo "${{PATH}}" | tr ':' '\\n' | head -n 10 | sed 's/^/  /'
echo "=========================================="

${{CONDA_PREFIX}}/bin/python -V
${{CONDA_PREFIX}}/bin/python -m snakemake --version

# Capture Snakemake plugin stack versions and environment size for debugging.
# Written before the PATH trim so env_size_bytes reflects the pre-trim state.
mkdir -p {self.analysis_paths.analysis_log_directory}
{{
    echo "captured: $(date -Iseconds)"
    echo "env_size_bytes: $(env | wc -c)"
    echo "path_length_chars: ${{#PATH}}"
    ${{CONDA_PREFIX}}/bin/python -m snakemake --version 2>/dev/null | sed 's/^/snakemake: /'
    ${{CONDA_PREFIX}}/bin/pip show \\
        snakemake-executor-plugin-slurm \\
        snakemake-executor-plugin-slurm-jobstep \\
        snakemake-interface-executor-plugins \\
        snakemake-interface-common \\
        2>/dev/null | grep -E "^(Name|Version):"
    ${{CONDA_PREFIX}}/bin/python --version 2>&1 | sed 's/^/python: /'
}} > {self.analysis_paths.analysis_log_directory}/snakemake_versions.txt

{self._tmux_sif_prelude()}

# Trim PATH and LD_LIBRARY_PATH before launching Snakemake.
# After module load and conda activate, PATH can exceed Linux ARG_MAX limits.
# The snakemake-executor-plugin-slurm calls scontrol inheriting the full
# environment; if the env is too large, it crashes with OSError: [Errno 7]
# Argument list too long. We scope the trim to just the Snakemake process
# using `env` so the surrounding tmux script is unaffected.
SLURM_BIN=$(dirname "$(command -v scontrol 2>/dev/null || echo "/opt/slurm/current/bin/scontrol")")

# Run Snakemake
cd {self.analysis_paths.analysis_dir}
echo "=== Starting Snakemake ==="
set +e
# Default the BLAS/OpenMP thread counts to 1 for Snakemake (a user-exported value wins).
# They also reach every submitted job, because the SLURM executor plugin uses --export=ALL.
env PATH="${{CONDA_PREFIX}}/bin:${{SLURM_BIN}}:/usr/local/bin:/usr/bin:/usr/sbin:/bin" \\
    LD_LIBRARY_PATH="${{CONDA_PREFIX}}/lib" \\
    {_SNAKEMAKE_THREAD_GUARD_SHELL_ASSIGNMENTS} \\
    ${{CONDA_PREFIX}}/bin/python -m snakemake \\
    --profile {config_dir} \\
    --snakefile {snakefile_path} \\
    --executor slurm \\
    --printshellcmds \\
    --slurm-efficiency-report \\
    --slurm-efficiency-report-path {efficiency_report_path}
snakemake_status=$?
echo "=== Snakemake completed at $(date) (exit: $snakemake_status) ==="
tmux kill-session -t {session_name}
exit $snakemake_status
}} >> {tmux_log} 2>&1
"""
            workflow_script.write_text(workflow_content)
            workflow_script.chmod(0o755)

            # Create detached tmux session (with module load on HPC)
            new_session_cmd = f"{module_load_prefix}tmux new-session -d -s {session_name} bash"

            tmux_result = subprocess.run(
                ["bash", "-c", new_session_cmd],
                capture_output=True,
                text=True,
                cwd=str(self.analysis_paths.analysis_dir),
            )

            if tmux_result.returncode != 0:
                error_msg = f"Failed to create tmux session: {tmux_result.stderr}"
                if verbose:
                    print(f"[Snakemake] ERROR: {error_msg}", flush=True)
                return {
                    "success": False,
                    "mode": "tmux",
                    "session_name": None,
                    "snakemake_pid": None,
                    "message": error_msg,
                }

            # Execute THE workflow script in the tmux session
            exec_cmd = f"bash {workflow_script}"
            send_keys_cmd = f"{module_load_prefix}tmux send-keys -t {session_name} {shlex.quote(exec_cmd)} Enter"

            send_cmd_result = subprocess.run(
                ["bash", "-c", send_keys_cmd],
                capture_output=True,
                text=True,
            )

            if send_cmd_result.returncode != 0:
                # Clean up the session (with module load on HPC)
                kill_session_cmd = f"{module_load_prefix}tmux kill-session -t {session_name}"
                subprocess.run(["bash", "-c", kill_session_cmd], capture_output=True)
                error_msg = f"Failed to send command to tmux session: {send_cmd_result.stderr}"
                if verbose:
                    print(f"[Snakemake] ERROR: {error_msg}", flush=True)
                return {
                    "success": False,
                    "mode": "tmux",
                    "session_name": None,
                    "snakemake_pid": None,
                    "message": error_msg,
                }

            # Wait a moment for process to start
            time.sleep(2)

            # Extract Snakemake PID from tmux session
            snakemake_pid = self._get_snakemake_pid_from_tmux(session_name)

            # Note: snakemake_pid may be None if Snakemake hasn't started yet

            # Capture the login node hostname for node-pinned reattach commands
            submission_node = socket.gethostname()

            # Persist session info to analysis log
            self.analysis.log.tmux_session_name.set(session_name)
            if snakemake_pid:
                self.analysis.log.snakemake_pid.set(snakemake_pid)
            self.analysis.log.workflow_submission_time.set(datetime.datetime.now().isoformat())
            self.analysis.log.workflow_submission_mode.set("tmux")
            self.analysis.log.workflow_submission_node.set(submission_node)

            # Determine the node to use in reattach commands. See _resolve_reattach_node for the
            # rule: the session can only live on submission_node, and the configured login_node is
            # a reachability hint that must not win inside a Slurm allocation.
            # The configured login_node is hpc_system_config.login_node.
            import os

            _login_node = self.cfg_hpc_system.login_node if self.cfg_hpc_system else None
            _in_slurm = "SLURM_JOB_ID" in os.environ
            reattach_node = self._resolve_reattach_node(submission_node, _login_node, _in_slurm)

            # Build node-pinned reattach commands (required when cluster uses
            # round-robin login load balancers, e.g. login.hpc.virginia.edu)
            module_load_cmd = self._get_module_load_prefix()
            if module_load_cmd:
                # On HPC: include module load tmux so a fresh SSH session can attach
                reattach_cmd = f"ssh {reattach_node} -t 'module load tmux && tmux attach -t {session_name}'"
                kill_cmd = f"ssh {reattach_node} -t 'module load tmux && tmux kill-session -t {session_name}'"
                list_cmd = f"ssh {reattach_node} -t 'module load tmux && tmux list-sessions'"
            else:
                reattach_cmd = f"tmux attach -t {session_name}"
                kill_cmd = f"tmux kill-session -t {session_name}"
                list_cmd = "tmux list-sessions"

            if verbose:
                print(
                    "[Snakemake] Tmux workflow submitted successfully",
                    flush=True,
                )
                print(f"[Snakemake] Session name: {session_name}", flush=True)
                print(f"[Snakemake] Submission node: {submission_node}", flush=True)
                if _in_slurm:
                    print(
                        "[Snakemake]   NOTE: this session runs INSIDE Slurm job "
                        f"{os.environ.get('SLURM_JOB_ID')} on {submission_node}. It ENDS when that "
                        "job ends, and a compute node is usually not reachable by ssh from a login "
                        "node — follow the log file above rather than attaching.",
                        flush=True,
                    )
                if snakemake_pid:
                    print(f"[Snakemake] Snakemake PID: {snakemake_pid}", flush=True)
                print(f"[Snakemake] Log file: {tmux_log}", flush=True)
                print("", flush=True)
                print("[Snakemake] Useful commands:", flush=True)
                print(f"[Snakemake]   Monitor log:      tail -f {tmux_log}", flush=True)
                print(
                    f"[Snakemake]   Attach to session: {reattach_cmd}",
                    flush=True,
                )
                print("[Snakemake]   Detach from session: Ctrl+B, then D", flush=True)
                print(
                    f"[Snakemake]   Kill this session: {kill_cmd}",
                    flush=True,
                )
                print(
                    f"[Snakemake]   List all sessions: {list_cmd}",
                    flush=True,
                )

            result_dict = {
                "success": True,
                "mode": "tmux",
                "session_name": session_name,
                "snakemake_pid": snakemake_pid,
                "message": f"Tmux workflow submitted (session: {session_name})",
            }

            # PENDING-recovery record (_queued/ sentinels), written HERE and not at the
            # caller. The caller's post-return site cannot express "the launch
            # succeeded": under wait_for_completion=True this method blocks for the
            # WHOLE run and then overwrites success with COMPLETION-success below, so
            # a caller-side `result.get("success")` guard reads a different predicate
            # than the one it names, and a driver killed mid-wait (walltime, node
            # fault, scancel, the queue-starvation guard) never returns here at all --
            # leaving _status/_queued/ empty for exactly the window it exists to
            # cover. This IS still write-after-launch: SLURM has accepted the
            # submission by the time result_dict is built, so a pre-launch exception
            # still leaves no orphan. executor-owns-sbatch => jobid None.
            if on_launch is not None:
                on_launch(None)

            if wait_for_completion:
                if verbose:
                    print("[Snakemake] Waiting for workflow completion...", flush=True)
                completion_info = self._wait_for_tmux_session_completion(
                    session_name=session_name,
                    verbose=verbose,
                    adopted_token_count=adopted_token_count,
                )
                result_dict.update(completion_info)
                result_dict["success"] = completion_info["completed"]

            return result_dict

        except Exception as e:
            error_msg = f"Failed to submit tmux workflow: {str(e)}"
            if verbose:
                print(f"[Snakemake] EXCEPTION: {error_msg}", flush=True)
            return {
                "success": False,
                "mode": "tmux",
                "session_name": None,
                "snakemake_pid": None,
                "message": error_msg,
            }

    def _get_module_load_prefix(self) -> str:
        """
        Build module load prefix for HPC tmux commands.

        Returns
        -------
        str
            Shell command prefix to load modules, or empty string if not on HPC
        """
        modules_str = self._resolve_additional_modules()

        # If we're in SLURM or using batch_job mode, always try to load tmux
        # Even if no other modules are specified, tmux might not be in default PATH
        if self.analysis.in_slurm or self.cfg_analysis.multi_sim_run_method == "batch_job":
            if modules_str:
                # modules_str is a space-separated string, e.g., "gcc/11.2.0 openmpi/4.1.1"
                return f"module purge && module load tmux {modules_str} && "
            else:
                # No other modules, but still load tmux on HPC
                return "module load tmux && "

        return ""

    def _get_snakemake_pid_from_tmux(self, session_name: str) -> int | None:
        """
        Extract Snakemake process ID from tmux session.

        Parameters
        ----------
        session_name : str
            Name of the tmux session

        Returns
        -------
        int | None
            Snakemake PID if found, None otherwise
        """
        module_load_prefix = self._get_module_load_prefix()
        try:
            # Get the shell PID in the tmux pane (with module load on HPC)
            list_panes_cmd = f"{module_load_prefix}tmux list-panes -t {session_name} -F '#{{pane_pid}}'"
            pane_pid_result = subprocess.run(
                ["bash", "-c", list_panes_cmd],
                capture_output=True,
                text=True,
            )

            if pane_pid_result.returncode != 0:
                return None

            shell_pid = int(pane_pid_result.stdout.strip())

            def find_snakemake_in_descendants(parent_pid: int) -> int | None:
                """Return the pid of the first descendant of ``parent_pid`` whose
                command line contains both "snakemake" and "python", or None.

                Recurses one generation at a time, because ``ps --ppid`` lists only
                direct children.
                """
                # Get direct children of this parent
                children_result = subprocess.run(
                    ["ps", "-o", "pid", "--ppid", str(parent_pid), "--no-headers"],
                    capture_output=True,
                    text=True,
                )

                if children_result.returncode != 0:
                    return None

                child_pids = [
                    int(pid.strip()) for pid in children_result.stdout.strip().split("\n") if pid.strip().isdigit()
                ]

                # Check each child process
                for child_pid in child_pids:
                    # Get the command line for this child
                    cmd_result = subprocess.run(
                        ["ps", "-o", "cmd", "-p", str(child_pid), "--no-headers"],
                        capture_output=True,
                        text=True,
                    )

                    if cmd_result.returncode == 0:
                        cmd = cmd_result.stdout.strip()
                        # Check if this is the Snakemake process
                        if "snakemake" in cmd and "python" in cmd:
                            return child_pid

                    # Recurse into this child's descendants
                    found_pid = find_snakemake_in_descendants(child_pid)
                    if found_pid:
                        return found_pid

                return None

            return find_snakemake_in_descendants(shell_pid)

        except Exception:
            return None

    def _status_progress_fingerprint(self) -> tuple[int, float]:
        """Forward-progress signal for the workflow wait watchdog.

        Returns ``(n_flags, max_mtime)`` over the analysis ``_status/`` subtree:
        the count of ``_status/*.flag`` completion markers plus the newest mtime
        of any file under ``_status/`` (which advances on every ``_submitted/`` /
        ``_queued/`` / ``_completed/`` / ``_failed/`` sentinel write). A change in
        either component between polls means the workflow made progress; a flat
        fingerprint across the stall window means it is stuck.
        """
        status_dir = self.analysis_paths.analysis_dir / "_status"
        if not status_dir.exists():
            return (0, 0.0)
        n_flags = 0
        max_mtime = 0.0
        for p in status_dir.rglob("*"):
            try:
                if p.is_file():
                    if p.name.endswith(".flag"):
                        n_flags += 1
                    m = p.stat().st_mtime
                    if m > max_mtime:
                        max_mtime = m
            except OSError:
                continue
        return (n_flags, max_mtime)

    def _tmux_slurm_run_uuid(self) -> str | None:
        """Newest ``SLURM run ID: {uuid}`` emitted by the SLURM executor, or None.

        Same file and newest-by-mtime selection as ``_tmux_snakemake_exit_status``:
        the generated ``run_workflow_tmux.sh`` redirects the whole Snakemake
        invocation into ``tmux_session_{timestamp}.log``, so the executor's
        ``logger.info(f"SLURM run ID: {self.run_uuid}")`` line lands there. The
        executor uses that uuid as the sbatch ``--name`` precisely to enable
        ``--name``-based status queries, which is how its OWN status loop tracks
        jobs -- so it is a working job-set key at every site the executor works at.
        """
        log_dir = self.analysis_paths.analysis_log_directory
        try:
            candidates = sorted(log_dir.glob("tmux_session_*.log"), key=lambda p: p.stat().st_mtime)
        except OSError:
            return None
        if not candidates:
            return None
        try:
            text = candidates[-1].read_text(errors="replace")
        except OSError:
            return None
        matches = re.findall(r"SLURM run ID:\s*([0-9a-fA-F-]{36})", text)
        return matches[-1] if matches else None

    def _tmux_slurm_run_uuids(self) -> tuple[str, ...]:
        """Every ``SLURM run ID`` uuid this analysis has run under, newest-first.

        The plural form exists so the liveness query is correct BY CONSTRUCTION
        rather than by read ordering. A resumed driver's adopted sims carry the
        PREVIOUS driver's uuid as their sbatch ``--job-name``; sourcing that uuid at
        the call site works only because the capture happens before the new tmux log
        is created, and nothing in the code expresses that constraint. Reading the
        whole log SET removes it: the prior driver's log is on disk either way, so no
        read order produces a wrong answer.

        Over-inclusion is inert, not merely tolerable. ``_workflow_has_live_slurm_jobs``
        returns ``states - _SACCT_DEAD_STATES``, so a long-dead uuid contributes only
        terminal rows and cannot inflate the live set. The list grows by one 36-byte
        uuid per prior driver invocation, which is why no cap is imposed.
        """
        log_dir = self.analysis_paths.analysis_log_directory
        try:
            candidates = sorted(log_dir.glob("tmux_session_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        except OSError:
            return ()
        seen: dict[str, None] = {}
        for path in candidates:
            try:
                text = path.read_text(errors="replace")
            except OSError:
                continue
            for uuid in reversed(re.findall(r"SLURM run ID:\s*([0-9a-fA-F-]{36})", text)):
                seen.setdefault(uuid, None)
        return tuple(seen)

    def _workflow_has_live_slurm_jobs(
        self, *, timeout_s: float = 20.0, extra_run_uuids: tuple[str, ...] = ()
    ) -> set[str]:
        """The set of non-terminal SLURM states this workflow run still owns.

        Liveness gate for the stall watchdog. On an executor-owns-sbatch site the
        toolkit never sees the per-rule job ids (the ``_status/_queued/`` payload
        jobid is null), so identity comes from the tmux log via
        ``_tmux_slurm_run_uuid`` and the job set is queried by sbatch ``--name``.
        Per-USER squeue is BLIND on this site's Hidden GPU partitions (see
        ``slurm_liveness.py``) -- never substitute a per-user form here.

        Fails OPEN: any inability to determine the job set returns {"PENDING"} -- a
        non-empty, non-terminal set meaning "assume live" -- so an sacct outage can
        only DELAY a stall kill, never cause one. Truthiness is preserved, so callers
        that only test liveness are unaffected by the widening.
        """
        run_uuids = self._tmux_slurm_run_uuids()
        # A RESUMED driver's adopted sims were submitted by the PREVIOUS driver and
        # carry ITS run_uuid as their sbatch --job-name, so a query naming only the
        # current uuid returns zero rows and this method's fail-open turns that into
        # {"PENDING"} -- the driver is blind to the very jobs it is waiting for.
        # Measured 2026-08-29: the three surviving a100 PENDING jobs carry JobName
        # cb4cc5fb-b338-409e-8a54-4aba886c3284, the dead driver's uuid. Per-token
        # jobids cannot close this on an executor-owns-sbatch site -- the _queued/
        # payload records null there by construction -- but the uuid SET can, because
        # the plugin sets --job-name to the run_uuid precisely to make --name
        # filtering work. Union-querying attributes no row to any token, so the
        # srun-step aliasing hazard (one allocation row shared by N tokens; see the aliasing
        # guard in _classify_stale_via_sacct) does not arise here.
        #
        # The uuid set is read from ALL tmux logs, NOT captured by the caller before
        # the new log is created. A caller-side capture is correct only by read
        # ORDERING -- an edit that moves the log creation earlier, or that adds a
        # second call site after it, silently returns the current uuid alone and
        # restores exactly the blindness described above. extra_run_uuids is retained
        # as the seam for a future toolkit-minted identity; no production
        # caller sets it.
        _seen: dict[str, None] = {}
        for _u in (*run_uuids, *extra_run_uuids):
            if _u:
                _seen.setdefault(_u, None)
        _names = list(_seen)
        if not _names:
            return {"PENDING"}
        starttime = (datetime.datetime.now() - datetime.timedelta(days=2)).strftime("%Y-%m-%dT%H:00")
        try:
            r = subprocess.run(
                [
                    "sacct",
                    "-X",
                    "--parsable2",
                    "--noheader",
                    "--clusters",
                    "all",
                    "--name",
                    ",".join(_names),
                    "--starttime",
                    starttime,
                    "-o",
                    "State",
                ],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return {"PENDING"}
        if r.returncode != 0:
            return {"PENDING"}
        states = {ln.split("|")[0].split()[0] for ln in r.stdout.splitlines() if ln.strip()}
        if not states:
            return {"PENDING"}
        return states - _SACCT_DEAD_STATES

    def _tmux_snakemake_exit_status(self, session_name: str) -> int | None:
        """Best-effort read of the Snakemake exit code from the tmux workflow log.

        ``_submit_tmux_workflow`` writes ``=== Snakemake completed at ... (exit: N) ===``
        to ``tmux_session_*.log`` before killing the session. Returns ``N`` when the
        line is present (the authoritative success/crash signal), else ``None``
        (session died before Snakemake wrote its exit line -> treat as crash).
        """
        import re

        log_dir = self.analysis_paths.analysis_log_directory
        try:
            candidates = sorted(log_dir.glob("tmux_session_*.log"), key=lambda p: p.stat().st_mtime)
        except OSError:
            return None
        if not candidates:
            return None
        try:
            text = candidates[-1].read_text(errors="replace")
        except OSError:
            return None
        matches = re.findall(r"Snakemake completed at .*?\(exit:\s*(\d+)\)", text)
        return int(matches[-1]) if matches else None

    def _write_du_halt_record(self, *, free_bytes: int, floor: int):
        """Record WHY the DU guard fired, before anything is cancelled."""
        import json
        from datetime import datetime

        adir = self.analysis_paths.analysis_dir
        du_total, du_mtime = None, None
        try:
            _du = adir / "_status" / "_du.json"
            if _du.exists():
                du_total = json.loads(_du.read_text()).get("total_bytes")
                du_mtime = datetime.fromtimestamp(_du.stat().st_mtime).astimezone().isoformat(timespec="seconds")
        except Exception:
            pass
        rec = adir / "_status" / "_halted_du.json"
        rec.parent.mkdir(parents=True, exist_ok=True)
        rec.write_text(
            json.dumps(
                {
                    "halted_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "free_bytes_observed": free_bytes,
                    "floor_bytes": floor,
                    "analysis_dir": str(adir),
                    "du_sentinel_total_bytes": du_total,
                    "du_sentinel_mtime": du_mtime,
                },
                indent=2,
            )
        )
        return rec

    def _wait_for_tmux_session_completion(
        self,
        session_name: str,
        verbose: bool = True,
        poll_interval_s: int = 5,
        no_progress_timeout_min: float | None = None,
        *,
        adopted_run_uuid: str | None = None,
        adopted_token_count: int = 0,
    ) -> dict:
        """
        Wait for the tmux workflow session, with a no-progress watchdog.

        Polls tmux session liveness AND the analysis ``_status/`` forward-progress
        fingerprint. If the session is alive but the fingerprint has not advanced
        for ``no_progress_timeout_min``, the workflow is declared STALLED, the tmux
        session is killed (Snakemake's SIGINT handler cancels its worker jobs), and
        ``completed=False`` is returned. When the session exits, the Snakemake exit
        code from the tmux log is consulted so an ABNORMAL death is reported as
        FAILED rather than success.

        Parameters
        ----------
        session_name : str
            Name of the tmux session
        verbose : bool
            Print status messages
        poll_interval_s : int
            Seconds between polls.
        no_progress_timeout_min : float | None
            SLURM-SILENT backstop, in minutes. When None, reads
            ``hpc_no_progress_timeout_min`` from analysis config; absent that, falls back
            to ``max(30, 6 * hpc_time_min_per_sim)``. That derivation scales with how long
            a sim RUNS, which is unrelated to how long the workflow may legitimately be
            SLURM-silent, and it is retained only so existing configs are unchanged. It is
            NOT a queue-wait tolerance: a queue-backed sweep is handled by the liveness
            gate (``_workflow_has_live_slurm_jobs``), which suspends this timer while SLURM
            reports live work, and a permanently starved queue by the separate
            ``hpc_max_queue_wait_min`` cap.

        Returns
        -------
        dict
            - completed: bool
            - message: str
        """
        module_load_prefix = self._get_module_load_prefix()
        if no_progress_timeout_min is None:
            # Config-owned backstop wins when set. The walltime-derived fallback is
            # retained ONLY for configs that do not set it: it scales with how long a
            # sim RUNS, which is unrelated to how long the workflow may legitimately be
            # SLURM-silent. The queue-wait dimension is handled by the liveness gate
            # (_workflow_has_live_slurm_jobs), not by this number.
            configured = getattr(self.cfg_analysis, "hpc_no_progress_timeout_min", None)
            if configured is not None:
                no_progress_timeout_min = float(configured)
            else:
                per_sim = getattr(self.cfg_analysis, "hpc_time_min_per_sim", None) or 5
                no_progress_timeout_min = max(30.0, 6.0 * float(per_sim))
        stall_seconds = no_progress_timeout_min * 60.0
        last_fp = self._status_progress_fingerprint()
        last_progress_t = time.monotonic()
        all_pending_since: float | None = None
        last_du_check_t = 0.0
        du_read_error_logged = False
        queue_starved_seconds = float(getattr(self.cfg_analysis, "hpc_max_queue_wait_min", None) or 720.0) * 60.0
        try:
            while True:
                has_session_cmd = f"{module_load_prefix}tmux has-session -t {session_name}"
                check_result = subprocess.run(
                    ["bash", "-c", has_session_cmd],
                    capture_output=True,
                    text=True,
                )

                if check_result.returncode != 0:
                    # Session gone -> consult the Snakemake exit code (session-absence
                    # is NOT proof of success; an abnormal death must read as FAILED).
                    exit_code = self._tmux_snakemake_exit_status(session_name)
                    if exit_code == 0:
                        if verbose:
                            print("[Snakemake] Tmux session exited cleanly (exit 0) - workflow complete", flush=True)
                        return {"completed": True, "message": "Workflow completed successfully"}
                    if verbose:
                        print(
                            f"[Snakemake] Tmux session ended abnormally "
                            f"(snakemake exit: {exit_code}) - workflow FAILED",
                            flush=True,
                        )
                    return {
                        "completed": False,
                        "message": f"Workflow failed: tmux session ended with snakemake exit {exit_code}",
                    }

                # The DU guard. UNSET -> no statvfs, no branch.
                # OWN CLOCK, deliberately: the loop's `now` is not bound until two
                # lines below, and borrowing a name bound elsewhere in the loop is
                # exactly what produced the defect this corrects. A self-contained
                # reference cannot break under a later reordering.
                _floor = self.cfg_hpc_system.halt_sims_below_free_bytes if self.cfg_hpc_system else None
                # TYPE-CHECK, not a null-check. `_floor is not None` admits any
                # non-None value -- a Mock attribute in a test fixture, a mis-typed
                # YAML value -- and the first `_free < _floor` then raises TypeError
                # INSIDE the supervisor loop, taking the driver down. Measured: four
                # pre-existing watchdog tests using a Mock analysis went red on the
                # null-check form. Mirrors generate_snakemake_config's
                # `assert isinstance(max_concurrent, int)` for the same reason.
                if isinstance(_floor, int) and _floor > 0:
                    import os  # function-local, matching this module's seven other os uses

                    _du_now = time.monotonic()
                    if _du_now - last_du_check_t >= _DU_POLL_INTERVAL_S:
                        last_du_check_t = _du_now
                        try:
                            _st = os.statvfs(self.analysis_paths.analysis_dir)
                            _free = _st.f_bavail * _st.f_frsize
                        except OSError as _e:
                            if not du_read_error_logged:
                                du_read_error_logged = True
                                print(f"[DU guard] statvfs unreadable ({_e}); guard inactive.", flush=True)
                            _free = None
                        if _free is not None and _free < _floor:
                            _rec = self._write_du_halt_record(free_bytes=_free, floor=_floor)
                            _res = self.analysis.cancel(verbose=verbose, rule_classes=("run_", "simulation_"))
                            # The returned mapping is the ONLY evidence about what was actually
                            # cancelled. Three states, not two: a key ABSENT means the arm that
                            # would have populated it was never reached; a key PRESENT and EMPTY
                            # means the arm ran and its selection found nothing, which does NOT
                            # establish that no sim remained queued (the selection reads
                            # _submitted/, blind to PENDING, and coerces an unanswerable squeue to
                            # an empty set). Only a NON-EMPTY key supports the deliberate-sparing
                            # sentence, and even then only about the jobs it saw.
                            _n_cancelled = _res.get("cancelled")
                            if _n_cancelled is None:
                                _du_cancel_msg = (
                                    "This cancel reported NO cancellation of simulation jobs; the queued "
                                    "and running sims are NOT known to be cancelled."
                                )
                            elif _n_cancelled:
                                _du_cancel_msg = (
                                    f"Cancelled {len(_n_cancelled)} simulation job(s); PROCESSING jobs left "
                                    f"running deliberately ([Q212])."
                                )
                            else:
                                _du_cancel_msg = (
                                    "The cancel arm ran and cancelled NO simulation job; whether any "
                                    "queued sim remained is not established by this result."
                                )
                            return {
                                "completed": False,
                                "message": (
                                    f"DU guard: {_free / 1e9:.1f} GB free is below the "
                                    f"{_floor / 1e9:.1f} GB floor. {_du_cancel_msg}"
                                    f" Details: {_rec}."
                                ),
                            }

                # Session alive: check forward progress against the stall window.
                fp = self._status_progress_fingerprint()
                now = time.monotonic()
                if fp != last_fp:
                    last_fp = fp
                    last_progress_t = now
                elif live_states := self._workflow_has_live_slurm_jobs(
                    extra_run_uuids=(adopted_run_uuid,) if adopted_run_uuid else ()
                ):
                    # A queue wait is fingerprint-silent: _status/ is written by
                    # WORKERS at process start/finish, so a SLURM-accepted-but-
                    # PENDING job contributes no evidence of progress. Live SLURM
                    # work IS forward progress the fingerprint cannot see, so the
                    # stall timer is SUSPENDED. Mirrors the wait-rule's in-loop-
                    # liveness design (see hpc_max_wait_for_inflight_min): liveness,
                    # not a walltime-derived timer, terminates the wait.
                    last_progress_t = now
                    # Queue-starvation bound: the liveness gate suspends the stall
                    # timer indefinitely, so a partition that never schedules this
                    # work would wait forever. Track how long the live set has been
                    # continuously ALL-PENDING; any RUNNING observation resets it.
                    # The queue-starvation clock must not run while this driver is
                    # tracking ADOPTED work. Its two consumers read one value with
                    # OPPOSITE safe directions: for the stall watchdog the fail-open
                    # {"PENDING"} correctly means "assume live, do not kill", while
                    # here the same value starts a countdown to a kill. On a resumed
                    # driver whose sims are all wait-rules that inversion is fatal --
                    # abandoning an adopted queue position is exactly what the cap is
                    # now meant to prevent. Death detection for adopted jobs is not
                    # lost by this: a terminal union-query result empties live_states
                    # and control falls to the stall timer below.
                    #
                    # RESIDUAL, disclosed rather than fixed. _workflow_has_live_slurm_jobs
                    # fails OPEN to {"PENDING"}, so a PERSISTENT sacct outage on a driver
                    # tracking adopted work disarms BOTH watchdogs at once: live_states is
                    # truthy every poll (resetting the stall timer) and this branch
                    # suppresses the starvation cap. The loop still terminates on session
                    # exit -- the first branch above -- so the driver is not stuck; what is
                    # disarmed is the ability to KILL a genuinely hung session while sacct
                    # is down. Do NOT price the driver's own walltime as the backstop: the
                    # documented batch_job deployment runs this tmux orchestrator on a
                    # LOGIN NODE, where no allocation walltime exists. The residual is
                    # accepted because its failure direction is "waits too long", which
                    # PRESERVES the adopted queue positions this whole mechanism exists to
                    # protect. The durable fix is to make the fail-open {"PENDING"}
                    # distinguishable from a real PENDING, so this arm can decline to
                    # suppress on an outage while the stall watchdog keeps its assume-live
                    # reading; that is a return-contract change and is not made here.
                    if adopted_token_count:
                        all_pending_since = None
                    elif live_states == {"PENDING"}:
                        if all_pending_since is None:
                            all_pending_since = now
                        elif now - all_pending_since > queue_starved_seconds:
                            subprocess.run(
                                ["bash", "-c", f"{module_load_prefix}tmux kill-session -t {session_name}"],
                                capture_output=True,
                            )
                            return {
                                "completed": False,
                                "message": (
                                    f"Workflow queue-starved: every SLURM job for this run has been "
                                    f"PENDING (never RUNNING) for {(now - all_pending_since) / 60:.0f} min, "
                                    f"exceeding the {queue_starved_seconds / 60:.0f} min queue-wait cap. "
                                    f"This is partition contention, NOT a hung workflow — check partition "
                                    f"load or re-target the partition. Last observed SLURM state set for "
                                    f"this run: {sorted(live_states)}. Killing the tmux session does NOT "
                                    f"cancel those jobs: tmux kill-session delivers SIGHUP, and Snakemake "
                                    f"registers a handler only for SIGTERM (job_scheduler.py), so the "
                                    f"executor's scancel path is never reached — measured 2026-08-29, "
                                    f"three queued jobs survived with their original submit times. Their "
                                    f"queue positions are INTACT and are recorded under "
                                    f"_status/_queued/, so RESUME (from_scratch=False) and the driver "
                                    f"will ADOPT them via wait-rules instead of re-submitting. Do NOT "
                                    f"re-run from scratch — that double-submits every still-queued sim."
                                ),
                            }
                    else:
                        all_pending_since = None
                elif now - last_progress_t > stall_seconds:
                    if verbose:
                        print(
                            f"[Snakemake] STALL: no _status/ progress for "
                            f"{no_progress_timeout_min:.0f} min while the tmux session is alive; "
                            f"killing the session and failing fast.",
                            flush=True,
                        )
                    subprocess.run(
                        ["bash", "-c", f"{module_load_prefix}tmux kill-session -t {session_name}"],
                        capture_output=True,
                    )
                    return {
                        "completed": False,
                        "message": (
                            f"Workflow stalled: no forward progress in _status/ for "
                            f"{no_progress_timeout_min:.0f} min (tmux session alive but not advancing); "
                            f"session killed."
                        ),
                    }

                time.sleep(poll_interval_s)

        except KeyboardInterrupt:
            if verbose:
                print("\n[Snakemake] Wait interrupted by user", flush=True)
            return {"completed": False, "message": "Wait interrupted by user"}
        except Exception as e:
            return {"completed": False, "message": f"Error while waiting: {str(e)}"}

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
        compression_level: int = 5,
        pickup_where_leftoff: bool = False,
        debug: bool = False,
        wait_for_completion: bool = False,
        dry_run: bool = False,
        verbose: bool = True,
        overrides: "RunOverrides | None" = None,
        override_report_formats: list[str] | None = None,
        extra_sbatch_args: list[str] | None = None,
        snakemake_diagnostics: SnakemakeDiagnostics | None = None,
    ) -> dict:
        """
        Submit workflow using Snakemake.

        The config's ``multi_sim_run_method`` chooses the execution path:
        ``1_job_many_srun_tasks`` submits a single SLURM job with multiple srun tasks
        inside, ``batch_job`` runs Snakemake in a tmux session that submits one SLURM job
        per rule, and ``local`` runs Snakemake locally or, with an explicit
        ``mode="slurm"``, through the SLURM executor (see ``mode``).

        Parameters
        ----------
        mode : Literal["local", "slurm", "auto"]
            Execution mode, read only for a ``multi_sim_run_method="local"`` config: the
            ``1_job_many_srun_tasks`` and ``batch_job`` branches route by that method and
            return before it is read. There ``orchestration.resolve_execution_locus``
            resolves ``"auto"`` from the config, never from SLURM environment variables, and
            passes an explicit ``"local"`` / ``"slurm"`` through.
        process_system_level_inputs : bool
            If True, process system-level inputs (DEM, Mannings) in the setup rule
        overwrite_system_inputs : bool
            If True, overwrite existing system input files
        run_setup_phase : bool
            If True, the generated setup rule invokes ``python -m hhemt.setup_workflow``
            (system-input preprocessing plus the solver-tier verify arms); when this and
            ``process_system_level_inputs`` are both False the rule only touches its
            completion flag. It does NOT compile: no emitted setup rule carries a
            ``--compile-*`` flag, so the rule ASSERTS the solver tier rather than
            building it. In container mode it performs no
            such check, because the SIF carries the binary.
        recompile_if_already_done_successfully : bool
            Forwarded to the generated setup rule's ``hhemt.setup_workflow``
            invocation as ``--recompile-if-already-done``, where the flag has no reachable
            consumer: each of that module's three pass-downs to ``TRITONSWMM_system``
            sits behind an ``args.compile_*`` gate that no emitted rule sets.
            The parameter itself is NOT dead —
            ``TRITONSWMM_system.compile_TRITON_SWMM`` / ``compile_TRITON_only`` /
            ``compile_SWMM`` each read it — but only when called directly, never
            through this workflow.
        prepare_scenarios : bool
            If True, each simulation will prepare its scenario before running
        overwrite_scenario_if_already_set_up : bool
            If True, overwrite existing scenarios
        rerun_swmm_hydro_if_outputs_exist : bool
            If True, rerun SWMM hydrology model even if outputs exist
        process_timeseries : bool
            If True, process timeseries outputs after each simulation
        which : Literal["TRITON", "SWMM", "both"]
            Which outputs to process (only used if process_timeseries=True)
        overrides : RunOverrides | None
            Runtime override carrier. ``None`` means an all-None carrier (read
            every value from the config). The builder reads ``clear_raw``
            (threaded to the emitted Snakefile rule shells), ``hpc_total_nodes``,
            and the two ``hpc_restart_times`` knobs; ``force_rerun`` is handled one
            layer up and ignored here.
        compression_level : int
            Compression level for output files (0-9)
        pickup_where_leftoff : bool
            If True, resume simulations from last checkpoint
        debug : bool
            The run's ``--debug`` flag, emitted as ``--debug`` on every run-simulation rule
            shell when True and on none when False, so the runner can make a coupled clean
            start keep the previous run's snapshot files.
        wait_for_completion : bool
            If True, wait for workflow completion (relevant for slurm jobs only)
        dry_run : bool
            If True, only perform a dry run and return that result
        verbose : bool
            If True, print progress messages

        Returns
        -------
        dict
            Status dictionary with keys defined by run_snakemake_local or
            _run_snakemake_slurm_detached
        """
        # Stash the diagnostics dataclass so the snakemake cmd-arg construction
        # sites (run_snakemake_local, _run_snakemake_slurm_detached,
        # _validate_batch_job_dry_run) can pick up the verbose/reason/log_path
        # flags without threading the kwarg through every internal signature.
        # A default-constructed instance is equivalent to passing None.
        self._active_snakemake_diagnostics = snakemake_diagnostics or SnakemakeDiagnostics()

        # Stash the retry overrides on the builder BEFORE
        # any generate_snakefile_content/generate_snakemake_config call below, so the
        # global-baseline (_other) and per-rule simulate (_simulate) emission sites read
        # them. None means "use the config knob". Stored here rather than threaded
        # through generate_snakemake_config's ~5 call sites.
        if overrides is None:
            from .orchestration import RunOverrides

            overrides = RunOverrides()
        # Unpack the carrier into the same local/instance names the rest of this
        # method (and its consume sites) already read — keeps every downstream use
        # byte-identical while collapsing the five individual kwargs to one carrier.
        override_clear_raw = overrides.clear_raw
        override_hpc_total_nodes = overrides.hpc_total_nodes
        self._override_hpc_restart_times_simulate = overrides.hpc_restart_times_simulate
        self._override_hpc_restart_times_other = overrides.hpc_restart_times_other

        # Check if we should use 1-job mode based on config
        multi_sim_method = self.cfg_analysis.multi_sim_run_method

        if override_hpc_total_nodes is not None and multi_sim_method != "1_job_many_srun_tasks":
            raise ConfigurationError(
                field="override_hpc_total_nodes",
                message=(
                    f"override_hpc_total_nodes is only valid when multi_sim_run_method='1_job_many_srun_tasks', "
                    f"but current method is '{multi_sim_method}'."
                ),
                config_path=None,
            )

        if extra_sbatch_args is not None and multi_sim_method != "1_job_many_srun_tasks":
            raise ConfigurationError(
                field="extra_sbatch_args",
                message=(
                    f"extra_sbatch_args is only valid when multi_sim_run_method='1_job_many_srun_tasks' "
                    f"(it appends #SBATCH lines to the generated run_workflow_1job.sh), "
                    f"but current method is '{multi_sim_method}'."
                ),
                config_path=None,
            )

        if multi_sim_method == "1_job_many_srun_tasks":
            # Always submit a batch job for 1-job mode
            if verbose:
                print(
                    "[Snakemake] Using 1-job many-srun-tasks mode",
                    flush=True,
                )

            # Reconcile in-flight submissions before the Snakefile build so the
            # alive set substitutes wait-rules for run-rules at emit time.
            alive_by_token = dict(self._reconcile_inflight_submissions())
            # Generate Snakefile content
            snakefile_content = self.generate_snakefile_content(
                process_system_level_inputs=process_system_level_inputs,
                overwrite_system_inputs=overwrite_system_inputs,
                run_setup_phase=run_setup_phase,
                recompile_if_already_done_successfully=recompile_if_already_done_successfully,
                prepare_scenarios=prepare_scenarios,
                overwrite_scenario_if_already_set_up=overwrite_scenario_if_already_set_up,
                rerun_swmm_hydro_if_outputs_exist=rerun_swmm_hydro_if_outputs_exist,
                process_timeseries=process_timeseries,
                which=which,
                override_clear_raw=override_clear_raw,
                compression_level=compression_level,
                pickup_where_leftoff=pickup_where_leftoff,
                debug=debug,
                override_report_formats=override_report_formats,
                alive_by_token=alive_by_token,
            )

            # Write Snakefile to disk
            snakefile_path = _resolve_snakefile_path(self.analysis_paths.analysis_dir, dry_run=dry_run)
            _write_snakefile_atomic(snakefile_path, snakefile_content)

            if verbose:
                print(f"[Snakemake] Snakefile generated: {snakefile_path}", flush=True)

            # Always perform a dry run validation first
            dry_run_result = self._validate_single_job_dry_run(
                snakefile_path=snakefile_path,
                analysis=self.analysis,
                verbose=verbose,
                override_hpc_total_nodes=override_hpc_total_nodes,
            )

            if dry_run:
                # Override mode to indicate intended execution context
                dry_run_result["mode"] = "single_job"
                self.analysis._refresh_log()
                return dry_run_result

            result = self._submit_single_job_workflow(
                snakefile_path=snakefile_path,
                wait_for_completion=wait_for_completion,
                verbose=verbose,
                override_hpc_total_nodes=override_hpc_total_nodes,
                extra_sbatch_args=extra_sbatch_args,
                # PENDING-recovery via _queued/ sentinels -- see the sibling note at
                # the batch_job call site. 1_job_many_srun_tasks is toolkit-owns-sbatch, so the allocation
                # jobid is recorded and the wait-runner's in-loop liveness probe
                # has a job to probe.
                on_launch=lambda jid: self._write_queued_sentinels(
                    self._planned_sim_tokens(), jid, self.analysis_paths.analysis_dir
                ),
            )

            # Sweep permanently-failed rules ONLY when we actually waited on the
            # allocation. _submit_single_job_workflow sbatch-submits and returns the
            # job_id without blocking unless wait_for_completion=True; sweeping a
            # still-running allocation would read an empty _status/_failed/ and report a
            # false-clean (the detached-mode hazard; detached runs are not swept).
            if wait_for_completion:
                # The allocation's Snakemake log is whatever file(s) the script's #SBATCH
                # error/output directives name, so its text is assembled from them and handed
                # to the sweep directly; `snakemake_logfile` names the first error file read.
                log_text = ""
                if isinstance(result, dict):
                    log_text, first_error = assemble_single_job_log_text(
                        result.get("script_path"), result.get("job_id")
                    )
                    if first_error is not None:
                        result["snakemake_logfile"] = first_error
                result = self._augment_result_with_partial_failures(result, log_text=log_text)

            self.analysis._refresh_log()
            return result

        if multi_sim_method == "batch_job":
            if verbose:
                print(
                    "[Snakemake] Using batch_job mode (tmux orchestration)",
                    flush=True,
                )

            # Reconcile in-flight submissions before the Snakefile build, so the
            # alive set substitutes wait-rules for run-rules at emit time.
            alive_by_token = dict(self._reconcile_inflight_submissions())
            snakefile_content = self.generate_snakefile_content(
                process_system_level_inputs=process_system_level_inputs,
                overwrite_system_inputs=overwrite_system_inputs,
                run_setup_phase=run_setup_phase,
                recompile_if_already_done_successfully=recompile_if_already_done_successfully,
                prepare_scenarios=prepare_scenarios,
                overwrite_scenario_if_already_set_up=overwrite_scenario_if_already_set_up,
                rerun_swmm_hydro_if_outputs_exist=rerun_swmm_hydro_if_outputs_exist,
                process_timeseries=process_timeseries,
                which=which,
                override_clear_raw=override_clear_raw,
                compression_level=compression_level,
                pickup_where_leftoff=pickup_where_leftoff,
                debug=debug,
                override_report_formats=override_report_formats,
                alive_by_token=alive_by_token,
            )

            snakefile_path = _resolve_snakefile_path(self.analysis_paths.analysis_dir, dry_run=dry_run)
            _write_snakefile_atomic(snakefile_path, snakefile_content)

            if verbose:
                print(f"[Snakemake] Snakefile generated: {snakefile_path}", flush=True)

            # Use batch_job dry run validation (same SLURM profile)
            dry_run_result = self._validate_batch_job_dry_run(
                snakefile_path=snakefile_path,
                verbose=verbose,
            )

            _raise_if_dry_run_failed(dry_run_result, phase="batch_job")

            if dry_run:
                self.analysis._refresh_log()
                return dry_run_result

            result = self._submit_tmux_workflow(
                snakefile_path=snakefile_path,
                wait_for_completion=wait_for_completion,
                verbose=verbose,
                # The _queued/ PENDING-recovery record is now written INSIDE the helper
                # at launch-success, before the optional blocking wait. It cannot be
                # written here: this call BLOCKS for the whole run under
                # wait_for_completion=True and never returns at all when the driver
                # is killed mid-wait. batch_job is executor-owns-sbatch, so the
                # per-rule jobids are never visible and the payload jobid is null.
                on_launch=lambda _jid: self._write_queued_sentinels(
                    self._planned_sim_tokens(), None, self.analysis_paths.analysis_dir
                ),
                # The queue-starvation cap must not run against work this driver
                # ADOPTED rather than submitted. alive_by_token is the same
                # reconcile result that drove the run-vs-wait rule substitution
                # above, so the cap and the DAG cannot disagree.
                adopted_token_count=len(alive_by_token),
            )

            self.analysis._refresh_log()
            return result

        # Standard workflow submission (existing logic)
        # The two slurm families return above, so this line is reachable only with
        # multi_sim_run_method == "local" and the call is equivalent to the former
        # `mode = "local"` fallthrough. Delegating rather than restating removes the
        # dependence on that reachability invariant holding forever.
        mode = resolve_execution_locus(mode, self.cfg_analysis.multi_sim_run_method)

        # Publish the resolved execution LOCUS to the report-tail
        # partition predicate in _make_rule_emission_context, which runs inside
        # the generate_snakefile_content call below. Set here (post-resolution,
        # pre-generate) so a `local` dispatch-family run under `--executor slurm`
        # gives its CPU plot rungs the CPU processing partition. The 1_job /
        # batch_job branches above do not set it — they are `!= "local"`, so the
        # predicate's first clause already emits the partition (byte-identical).
        self._resolved_execution_locus = mode

        if verbose:
            print(f"[Snakemake] Submitting workflow in {mode} mode", flush=True)

        # Reconcile in-flight submissions before the Snakefile build, so the
        # alive set substitutes wait-rules for run-rules at emit time.
        alive_by_token = dict(self._reconcile_inflight_submissions())
        # Generate Snakefile content
        snakefile_content = self.generate_snakefile_content(
            process_system_level_inputs=process_system_level_inputs,
            overwrite_system_inputs=overwrite_system_inputs,
            run_setup_phase=run_setup_phase,
            recompile_if_already_done_successfully=recompile_if_already_done_successfully,
            prepare_scenarios=prepare_scenarios,
            overwrite_scenario_if_already_set_up=overwrite_scenario_if_already_set_up,
            rerun_swmm_hydro_if_outputs_exist=rerun_swmm_hydro_if_outputs_exist,
            process_timeseries=process_timeseries,
            which=which,
            override_clear_raw=override_clear_raw,
            compression_level=compression_level,
            pickup_where_leftoff=pickup_where_leftoff,
            debug=debug,
            override_report_formats=override_report_formats,
            alive_by_token=alive_by_token,
        )

        # Write Snakefile to disk
        snakefile_path = _resolve_snakefile_path(self.analysis_paths.analysis_dir, dry_run=dry_run)
        _write_snakefile_atomic(snakefile_path, snakefile_content)

        if verbose:
            print(f"[Snakemake] Snakefile generated: {snakefile_path}", flush=True)

        # Always perform a dry run first
        if mode == "local":
            dry_run_result = self.run_snakemake_local(
                snakefile_path=snakefile_path,
                verbose=verbose,
                dry_run=True,
            )
        else:  # slurm
            dry_run_result = self._run_snakemake_slurm_detached(
                snakefile_path=snakefile_path,
                wait_for_completion=True,
                verbose=verbose,
                dry_run=True,
            )

        _raise_if_dry_run_failed(dry_run_result, phase=mode)

        if dry_run:
            self.analysis._refresh_log()
            return dry_run_result

        # Submit workflow based on mode
        if mode == "local":
            result = self.run_snakemake_local(
                snakefile_path=snakefile_path,
                verbose=verbose,
            )
            # Blocking path: sweep permanently-failed rules into the result so a single
            # non-retryable failure surfaces even though --keep-going completed the rest.
            result = self._augment_result_with_partial_failures(result)
        else:  # slurm
            # Detached (_run_snakemake_slurm_detached returns before the run finishes):
            # no in-process completion point to sweep, so detached runs are not swept.
            result = self._run_snakemake_slurm_detached(
                snakefile_path=snakefile_path,
                wait_for_completion=wait_for_completion,
                verbose=verbose,
            )

        self.analysis._refresh_log()
        return result

    def _stage_reprocess_snakefile(
        self,
        *,
        start_with: Literal["process", "consolidate", "render"],
        execution_mode: Literal["auto", "local", "slurm"],
        multi_sim_run_method_override: str | None,
        override_report_formats: list[str] | None,
        verbose: bool,
    ) -> tuple[Path, Literal["local", "slurm"]]:
        """Resolve the execution mode and write the reprocess Snakefile; start no Snakemake process.

        The first half of ``submit_reprocess_workflow``, split out so the Snakefile it writes (and the
        ``override_report_formats`` it is told to write for) can be checked without a launch.
        """
        from hhemt.reprocess_snakefile_generator import (
            write_reprocess_snakefile,
        )

        # Effective execution dispatch — reprocess overrides take precedence.
        effective_method = (
            multi_sim_run_method_override
            if multi_sim_run_method_override is not None
            else self.cfg_analysis.multi_sim_run_method
        )
        mode: Literal["local", "slurm"] = resolve_execution_locus(execution_mode, effective_method)

        if verbose:
            print(
                f"[Snakemake] Submitting reprocess workflow (start_with={start_with!r}, "
                f"mode={mode}, method={effective_method})",
                flush=True,
            )

        # Write the reprocess-scoped Snakefile.
        snakefile_path = write_reprocess_snakefile(
            self, start_with=start_with, override_report_formats=override_report_formats
        )
        if verbose:
            print(
                f"[Snakemake] Reprocess Snakefile generated: {snakefile_path}",
                flush=True,
            )
        return snakefile_path, mode

    def submit_reprocess_workflow(
        self,
        *,
        start_with: Literal["process", "consolidate", "render"],
        execution_mode: Literal["auto", "local", "slurm"] = "auto",
        multi_sim_run_method_override: str | None = None,
        claimed_driver_id: str | None = None,
        dry_run: bool = False,
        verbose: bool = True,
        override_report_formats: list[str] | None = None,
    ) -> dict:
        """Submit a reprocess-scoped workflow against existing sim outputs.

        Re-runs downstream stages (process / consolidate / plot / render)
        without re-running simulations. Shares ``{analysis_dir}/.snakemake/``
        with the run path and uses ``--nolock`` so it coexists with queued/
        running SLURM sim workers without touching the shared lock; the
        ``_status/_orchestrator/`` liveness gate refuses fast only when a live
        orchestration driver for the same analysis exists.

        Parameters
        ----------
        start_with
            Downstream stage to re-fire from. See
            :func:`hhemt.reprocess_snakefile_generator.generate_reprocess_snakefile`
            for the stage → re-emitted rule mapping.
        execution_mode
            ``"auto"`` resolves from config via ``resolve_execution_locus`` (never
            from the SLURM environment); ``"local"`` forces local subprocess
            execution; ``"slurm"`` forces SLURM submission.
        multi_sim_run_method_override
            When set, takes precedence over the analysis's configured
            ``multi_sim_run_method`` for execution dispatch. Used by
            :meth:`TRITONSWMM_analysis.reprocess` to force the
            ``1_job_many_srun_tasks`` method to ``batch_job`` semantics on
            reprocess paths (the original allocation contract does not
            apply to reprocess).
        dry_run
            If True, runs ``snakemake --dry-run`` only and returns.
        verbose
            If True, print progress messages.
        override_report_formats
            Report formats the reprocess Snakefile renders. ``None`` (default) reads
            ``report.interactive.report_html_mode``; a list overrides it.

        Returns
        -------
        dict
            Status dictionary matching the run-path's shape (``success``,
            ``mode``, ``snakefile_path``, ``job_id``, ``message``,
            ``snakemake_logfile``).
        """
        snakefile_path, mode = SnakemakeWorkflowBuilder._stage_reprocess_snakefile(
            self,
            start_with=start_with,
            execution_mode=execution_mode,
            multi_sim_run_method_override=multi_sim_run_method_override,
            override_report_formats=override_report_formats,
            verbose=verbose,
        )

        # Logs.
        logs_dir = self.analysis_paths.analysis_log_directory
        logs_dir.mkdir(parents=True, exist_ok=True)
        logfile_name = "snakemake_reprocess_dry_run.log" if dry_run else "snakemake_reprocess.log"
        snakemake_logfile = logs_dir / logfile_name

        # Snakemake working directory: ``analysis_dir`` itself. An earlier
        # design used ``--directory analysis_dir/.snakemake_reprocess``
        # to isolate the reprocess driver's ``.snakemake/`` state from a
        # parallel live sim driver, but Snakemake's ``--directory`` flag also
        # re-roots every relative path in the Snakefile (rule inputs/outputs)
        # against the working dir — which breaks resolution of
        # ``_status/c_run_*.flag`` and every other relative artifact path
        # because those live in ``analysis_dir/_status/``, not
        # ``.snakemake_reprocess/_status/``. The reprocess Snakefile lives at a
        # distinct path (``Snakefile.reprocess``). NOTE: Snakemake locks are
        # keyed on the working-directory input/output file SET (a file-set
        # intersection in persistence.py), NOT the Snakefile path — so a
        # distinct Snakefile provides NO lock isolation. Coexistence with a
        # live ``rule run_*`` driver is therefore handled by ``--nolock`` on
        # the reprocess invocation plus the ``_status/_orchestrator/`` liveness
        # gate, which is the concurrency authority.
        reprocess_working_dir = self.analysis_paths.analysis_dir

        # Build the snakemake command. Reuses the run/submit base command and
        # adds ``--rerun-triggers mtime`` so downstream rules only re-fire
        # when outputs are missing or older — the surgical reprocess intent.
        cmd_args = self._get_snakemake_base_cmd() + [
            "--snakefile",
            str(snakefile_path),
            "--rerun-triggers",
            "mtime",
            "--nolock",
        ]

        if mode == "local":
            local_cores = self.cfg_analysis.local_cpu_cores_for_workflow
            assert isinstance(local_cores, int), "local_cpu_cores_for_workflow must be specified for local runs"
            if local_cores > 1:
                cmd_args.extend(["--cores", str(local_cores)])
            else:
                cmd_args.extend(["--cores", "1"])
        else:  # slurm
            # Build slurm profile (same as the run path) — reprocess inherits
            # the analysis's slurm submission contract for downstream rules.
            config = self.generate_snakemake_config(mode="slurm")
            config_dir = self.write_snakemake_config(config, mode="slurm")
            cmd_args.extend(
                [
                    "--profile",
                    str(config_dir),
                    "--executor",
                    "slurm",
                    "--printshellcmds",
                ]
            )

        if dry_run:
            cmd_args.append("--dry-run")

        # Reprocess concurrency gate: refuse fast with a WorkflowError —
        # never input() — when a live orchestration DRIVER for this analysis
        # exists. Default-safe when no _orchestrator/ sentinel is present,
        # and coexists with queued/running _submitted/ sim WORKERS. Skipped
        # for dry runs (planning only — nothing is submitted, no zarr is written).
        # When the FACADE already claimed (claimed_driver_id, via
        # _acquire_reprocess_driver_claim) the gate ran BEFORE the facade's
        # destructive invalidation and the self-sentinel is already on disk;
        # re-gating here would find our OWN sentinel and self-deadlock, so the
        # claim is ADOPTED rather than re-taken.
        import os

        from hhemt import orchestrator_sentinels as _osent

        driver_id = claimed_driver_id if claimed_driver_id is not None else _osent.new_driver_id()
        remove_self_sentinel = claimed_driver_id is not None and not dry_run
        if claimed_driver_id is not None:
            # Ownership transfers here. The facade's same-process re-entry
            # release must no longer fire for this id, or a second reprocess in
            # one interpreter would delete a DETACHED driver's still-meaningful
            # sentinel — the one the gate reclaims via `ps -p` after exit.
            self._reprocess_claim_driver_id = None
        if not dry_run and claimed_driver_id is None:
            gate_err = self._orchestrator_liveness_gate(
                analysis_dir=self.analysis_paths.analysis_dir,
                exclude_driver_id=driver_id,
            )
            if gate_err is not None:
                raise gate_err
            # Reprocess self-sentinel: write-own-then-scan-others mutual
            # exclusion vs a second reprocess. Always mode="local"/pid=os.getpid()
            # — reprocess overrides 1_job_many_srun_tasks -> batch_job but never
            # allocates its own tmux/sbatch driver, so it never produces a
            # tmux/sbatch self-sentinel. A blocking-local reprocess removes it in
            # the finally; a detached Popen reprocess leaves it (reclaimed by the
            # gate's ps -p {pid} arm once this login-node process exits).
            _osent.write_orchestrator_sentinel(
                self.analysis_paths.analysis_dir,
                driver_id=driver_id,
                workflow_submission_mode="local",
                pid=os.getpid(),
            )
            remove_self_sentinel = True

        try:
            # Facade — reconciliation against analysis_dir/_status/_submitted/.
            # skip_lock_check=True bypasses the toolkit-side input() prompt; the
            # orchestrator-liveness gate above is the concurrency authority and
            # --nolock is on the subprocess. The reconciliation this call runs still
            # protects reprocess from a parallel live sim driver double-submitting.
            self._pre_snakemake_invocation_guards(
                snakefile_path,
                dry_run=dry_run,
                verbose=verbose,
                working_dir=reprocess_working_dir,
                skip_lock_check=True,
            )

            # Subprocess invocation. Local runs block; slurm runs detach (the run
            # path's distinction is preserved here).
            if mode == "local":
                with open(snakemake_logfile, "w") as log_f:
                    result = subprocess.run(
                        cmd_args,
                        cwd=str(self.analysis_paths.analysis_dir),
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                if verbose:
                    print(f"[Snakemake] command: \n     {' '.join(cmd_args)}")
                if result.returncode != 0:
                    return {
                        "success": False,
                        "mode": "local",
                        "snakefile_path": snakefile_path,
                        "job_id": None,
                        "message": (f"Snakemake reprocess failed. See {snakemake_logfile} for details."),
                        "snakemake_logfile": snakemake_logfile,
                    }
                if verbose:
                    print("[Snakemake] Reprocess completed successfully", flush=True)
                self.analysis._refresh_log()
                return {
                    "success": True,
                    "mode": "local",
                    "snakefile_path": snakefile_path,
                    "job_id": None,
                    "message": "Reprocess completed successfully",
                    "snakemake_logfile": snakemake_logfile,
                }

            # slurm path
            with open(snakemake_logfile, "w") as log_f:
                proc = subprocess.Popen(
                    cmd_args,
                    cwd=str(self.analysis_paths.analysis_dir),
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            if verbose:
                print(
                    f"[Snakemake] Reprocess submitted to background (PID: {proc.pid})",
                    flush=True,
                )
            # Detached driver: leave the self-sentinel for the gate's liveness
            # reclaim — do NOT remove it in the finally.
            remove_self_sentinel = False
            self.analysis._refresh_log()
            return {
                "success": True,
                "mode": "slurm",
                "snakefile_path": snakefile_path,
                "job_id": None,
                "message": "Reprocess submitted to SLURM (detached)",
                "process": proc,
                "snakemake_logfile": snakemake_logfile,
            }
        finally:
            if remove_self_sentinel:
                _osent.remove_orchestrator_sentinel(self.analysis_paths.analysis_dir, driver_id)

    def submit_static_plots_workflow(
        self,
        *,
        resolved_static_plot_configs: "list[Path]",
        static_config_ids: "list[str] | None" = None,
        execution_mode: Literal["auto", "local", "slurm"] = "auto",
        dry_run: bool = False,
        verbose: bool = True,
    ) -> dict:
        """Submit the publication static-plots workflow.

        Writes ``{analysis_dir}/Snakefile.static`` (one bare-output rule per
        static-plot ID + ``rule all``; NO ``render_report``, NO ``report()``
        wrapper) and dispatches it via the SAME execution plumbing as
        run()/reprocess(). Modeled verbatim on :meth:`submit_reprocess_workflow`
        with three differences: (a) the static Snakefile generator replaces the
        reprocess one; (b) NO ``--rerun-triggers mtime`` — the static path uses
        Snakemake's DEFAULT rerun triggers (a first-run static render has no
        prior outputs, so the surgical mtime-only intent of reprocess does not
        apply); (c) ``static_config_ids`` filters the harvested rule set to the
        named subset. ``static_plots/{plot_id}.{ext}`` outputs are disjoint from
        the run/reprocess output set, so ``--nolock`` + ``skip_lock_check=True``
        plus the orchestrator-liveness gate are the concurrency contract (the
        Snakemake working-dir lock is keyed on the input/output file SET, so a
        distinct ``Snakefile.static`` gives NO lock isolation).

        Parameters
        ----------
        resolved_static_plot_configs
            The override-resolved list of per-plot config YAML paths, computed
            at the :meth:`TRITONSWMM_analysis.static_plots` facade and threaded
            DOWN (NOT re-read from ``cfg_analysis`` here) so a passed override is
            honored, so the facade and this builder cannot disagree on the set.
        static_config_ids
            When non-None, restrict the emitted rules to configs whose
            ``plot_id`` is in this set; None emits a rule for every resolved
            config.
        execution_mode
            ``"auto"`` resolves from config via ``resolve_execution_locus`` (never
            from the SLURM environment); ``"local"`` / ``"slurm"`` force it.
        dry_run
            If True, runs ``snakemake --dry-run`` only and returns.
        verbose
            If True, print progress messages.

        Returns
        -------
        dict
            Status dictionary matching the run-path's shape (``success``,
            ``mode``, ``snakefile_path``, ``job_id``, ``message``,
            ``snakemake_logfile``).
        """
        from hhemt.static_snakefile_generator import write_static_snakefile

        effective_method = self.cfg_analysis.multi_sim_run_method
        mode: Literal["local", "slurm"] = resolve_execution_locus(execution_mode, effective_method)

        if verbose:
            print(
                f"[Snakemake] Submitting static-plots workflow (mode={mode}, method={effective_method})",
                flush=True,
            )

        # Write the static-plots Snakefile. The resolved config list is threaded
        # DOWN from the facade (anti-drift); static_config_ids subset-filtering is
        # applied at the harvest site inside the generator.
        snakefile_path = write_static_snakefile(
            self.analysis,
            static_plot_configs=resolved_static_plot_configs,
            config_args_str=self._get_config_args() + self._report_config_args(),
            static_backend=self._get_report_cfg_static_backend(),
            static_config_ids=static_config_ids,
        )
        if verbose:
            print(f"[Snakemake] Static-plots Snakefile generated: {snakefile_path}", flush=True)

        # Logs.
        logs_dir = self.analysis_paths.analysis_log_directory
        logs_dir.mkdir(parents=True, exist_ok=True)
        logfile_name = "snakemake_static_plots_dry_run.log" if dry_run else "snakemake_static_plots.log"
        snakemake_logfile = logs_dir / logfile_name

        # Working dir is analysis_dir itself (relative artifact paths resolve
        # there). Snakemake locks are keyed on the working-dir input/output file
        # SET, NOT the Snakefile path, so a distinct Snakefile.static gives NO
        # lock isolation — coexistence is handled by --nolock + the
        # orchestrator-liveness gate (see submit_reprocess_workflow).
        static_working_dir = self.analysis_paths.analysis_dir

        # Build the snakemake command. Reuses the run/submit base command. NO
        # ``--rerun-triggers mtime`` — the static path uses Snakemake's DEFAULT
        # rerun triggers (a first-run static render has no prior outputs).
        cmd_args = self._get_snakemake_base_cmd() + [
            "--snakefile",
            str(snakefile_path),
            "--nolock",
        ]

        if mode == "local":
            local_cores = self.cfg_analysis.local_cpu_cores_for_workflow
            assert isinstance(local_cores, int), "local_cpu_cores_for_workflow must be specified for local runs"
            if local_cores > 1:
                cmd_args.extend(["--cores", str(local_cores)])
            else:
                cmd_args.extend(["--cores", "1"])
        else:  # slurm
            config = self.generate_snakemake_config(mode="slurm")
            config_dir = self.write_snakemake_config(config, mode="slurm")
            cmd_args.extend(
                [
                    "--profile",
                    str(config_dir),
                    "--executor",
                    "slurm",
                    "--printshellcmds",
                ]
            )

        if dry_run:
            cmd_args.append("--dry-run")

        # Static-render concurrency gate: refuse fast with a WorkflowError — never
        # input() — when a live orchestration DRIVER for this analysis exists.
        # Default-safe when no _orchestrator/ sentinel is present, and coexists
        # with queued/running _submitted/ sim WORKERS. Skipped for dry runs.
        import os

        from hhemt import orchestrator_sentinels as _osent

        driver_id = _osent.new_driver_id()
        remove_self_sentinel = False
        if not dry_run:
            gate_err = self._orchestrator_liveness_gate(
                analysis_dir=self.analysis_paths.analysis_dir,
                exclude_driver_id=driver_id,
            )
            if gate_err is not None:
                raise gate_err
            _osent.write_orchestrator_sentinel(
                self.analysis_paths.analysis_dir,
                driver_id=driver_id,
                workflow_submission_mode="local",
                pid=os.getpid(),
            )
            remove_self_sentinel = True

        try:
            # skip_lock_check=True bypasses the toolkit-side input() prompt; the
            # orchestrator-liveness gate above is the concurrency authority and
            # --nolock is on the subprocess.
            self._pre_snakemake_invocation_guards(
                snakefile_path,
                dry_run=dry_run,
                verbose=verbose,
                working_dir=static_working_dir,
                skip_lock_check=True,
            )

            if mode == "local":
                with open(snakemake_logfile, "w") as log_f:
                    result = subprocess.run(
                        cmd_args,
                        cwd=str(self.analysis_paths.analysis_dir),
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                if verbose:
                    print(f"[Snakemake] command: \n     {' '.join(cmd_args)}")
                if result.returncode != 0:
                    return {
                        "success": False,
                        "mode": "local",
                        "snakefile_path": snakefile_path,
                        "job_id": None,
                        "message": (f"Snakemake static-plots failed. See {snakemake_logfile} for details."),
                        "snakemake_logfile": snakemake_logfile,
                    }
                if verbose:
                    print("[Snakemake] Static plots completed successfully", flush=True)
                self.analysis._refresh_log()
                return {
                    "success": True,
                    "mode": "local",
                    "snakefile_path": snakefile_path,
                    "job_id": None,
                    "message": "Static plots completed successfully",
                    "snakemake_logfile": snakemake_logfile,
                }

            # slurm path
            with open(snakemake_logfile, "w") as log_f:
                proc = subprocess.Popen(
                    cmd_args,
                    cwd=str(self.analysis_paths.analysis_dir),
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            if verbose:
                print(
                    f"[Snakemake] Static plots submitted to background (PID: {proc.pid})",
                    flush=True,
                )
            # Detached driver: leave the self-sentinel for the gate's liveness reclaim.
            remove_self_sentinel = False
            self.analysis._refresh_log()
            return {
                "success": True,
                "mode": "slurm",
                "snakefile_path": snakefile_path,
                "job_id": None,
                "message": "Static plots submitted to SLURM (detached)",
                "process": proc,
                "snakemake_logfile": snakemake_logfile,
            }
        finally:
            if remove_self_sentinel:
                _osent.remove_orchestrator_sentinel(self.analysis_paths.analysis_dir, driver_id)

    def _classify_live_sentinels(
        self,
        sentinel_paths: list[Path],
        *,
        reclaim_dead: bool = True,
    ) -> list[tuple[str, str]]:
        """Classify submitted-sentinel files by SLURM job liveness.

        Returns the list of ``(sentinel_stem, job_id)`` tuples for sentinels
        whose recorded SLURM job is still live per the module-level
        :func:`_slurm_job_is_live` helper. When ``reclaim_dead=True`` (the
        default), sentinels whose recorded job is CONFIRMED dead or whose JSON
        payload is corrupt are unlinked in-place — matching the original
        behavior of :meth:`_reconcile_inflight_submissions`. Pass
        ``reclaim_dead=False`` from the delete path so the destructive sentinel
        sweep is owned by the delete workflow itself (not by the preflight
        guard).

        A "not live" answer from squeue is CORROBORATED before anything is
        reclaimed or omitted — see :func:`_corroborate_not_live`, whose three
        answers are dead / alive / unknown. Only ``"dead"`` resolves a sentinel
        on the probe's own verdict. ``"alive"`` keeps it unconditionally.
        ``"unknown"`` — no accounting row, a purged record, an absent or
        timed-out ``sacct`` — keeps it only until the sentinel's own mtime
        passes :func:`_max_plausible_job_lifetime_min`, after which it resolves
        like a confirmed death. That age tier is what bounds the hold, mirroring
        the third state of :meth:`_classify_stale_via_sacct`. A sentinel
        carrying NO job id has nothing to probe and nothing to corroborate, and
        resolves exactly as it did before this corroboration existed.

        The age tier applies on BOTH ``reclaim_dead`` paths, because the
        unbounded alternative is worse than the miss it would prevent: an
        aged-out inventory record would otherwise read as live forever and
        refuse every ``analysis.delete()`` on this tree until an operator
        passed ``override_in_flight``. ``reclaim_dead`` gates the UNLINK only —
        never whether the sentinel counts as live.

        Extracted from the body of :meth:`_reconcile_inflight_submissions` so
        the delete-path guard can share the classification primitive.
        """
        import json

        if not sentinel_paths:
            return []

        # Same bound, same helper, same default slack as the sibling mtime
        # fail-safes (_classify_stale_via_sacct, _orchestrator_liveness_gate):
        # one definition of "this could not possibly still be running".
        max_plausible_s = _max_plausible_job_lifetime_min(self.cfg_analysis) * 60

        alive: list[tuple[str, str]] = []
        for s in sentinel_paths:
            try:
                jid = str(json.loads(s.read_text()).get("slurm_jobid") or "")
            except json.JSONDecodeError:
                print(
                    f"[reconcile] WARNING: corrupt sentinel {s.name}; "
                    f"{'deleting and skipping' if reclaim_dead else 'skipping (not reclaimed)'}",
                    file=sys.stderr,
                    flush=True,
                )
                if reclaim_dead:
                    # EXEMPT-DU: status-flag
                    s.unlink(missing_ok=True)
                continue
            except OSError as _e:
                raise WorkflowError(
                    phase="preflight-reconciliation",
                    return_code=1,
                    stderr=(f"Failed to read sentinel {s}: {_e}. Retry, or inspect _status/_submitted/ manually."),
                ) from _e
            if jid and _slurm_job_is_live(jid):
                alive.append((s.stem, jid))
                continue
            if jid:
                verdict = _corroborate_not_live(jid)
                if verdict == "alive":
                    alive.append((s.stem, jid))
                    continue
                if verdict == "unknown":
                    # Hold, but only while the sentinel is young enough that
                    # the job it names could still be running.
                    try:
                        age_s = time.time() - s.stat().st_mtime
                    except OSError:
                        age_s = max_plausible_s + 1
                    if age_s < max_plausible_s:
                        alive.append((s.stem, jid))
                        continue
            # Resolved, on one of three grounds: no job id was recorded (nothing
            # to probe and nothing to corroborate — the pre-corroboration
            # behaviour), a corroborated death, or an age-expired unknown.
            if reclaim_dead:
                # EXEMPT-DU: status-flag
                s.unlink(missing_ok=True)  # DEAD/stale → reclaim
        return alive

    def _classify_via_state_markers(
        self,
        sentinel_paths: list[Path],
        *,
        reclaim_completed: bool = True,
        analysis_dir: Path | None = None,
    ) -> list[tuple[str, str]]:
        """Classify submitted-sentinel files by state-marker presence.

        Sentinel-only liveness primitive (no SLURM CLI probes). For each
        submitted-sentinel under ``_status/_submitted/``, check for the
        existence of a sibling marker under
        ``_status/_completed/{rule_token}.json`` or
        ``_status/_failed/{rule_token}.json``. Classification:

        - Marker present (completed or failed) → not alive; the runner has
          finished and the submitted-sentinel will be cleaned up by the
          runner's finally (or has been racy-deleted already). When
          ``reclaim_completed=True`` (the default), the submitted-sentinel
          is unlinked here as a safety net.
        - No marker present → alive (the original SLURM job is still
          running, or has died at the OS level before the finally fired).

        The returned alive list carries ``(sentinel_stem, slurm_jobid)``
        tuples — same shape as :meth:`_classify_live_sentinels` so callers
        can treat them interchangeably from the alive-set side. The
        dead-side behavior differs: :meth:`_classify_live_sentinels`
        returns from squeue state; this helper returns from marker
        presence.

        """
        import json

        alive: list[tuple[str, str]] = []
        base_dir = analysis_dir if analysis_dir is not None else self.analysis_paths.analysis_dir
        completed_dir = base_dir / "_status" / "_completed"
        failed_dir = base_dir / "_status" / "_failed"
        for s in sentinel_paths:
            rule_token = s.stem
            completed = completed_dir / f"{rule_token}.json"
            failed = failed_dir / f"{rule_token}.json"
            if completed.exists() or failed.exists():
                if reclaim_completed:
                    # EXEMPT-DU: status-flag
                    s.unlink(missing_ok=True)
                continue
            try:
                jid = str(json.loads(s.read_text()).get("slurm_jobid") or "")
            except (json.JSONDecodeError, OSError):
                # Corrupt sentinel; classify as alive conservatively (a
                # subsequent wait-rule will time out at the hpc_max_wait_for_inflight_min cap).
                jid = ""
            alive.append((rule_token, jid))
        return alive

    def _classify_stale_via_sacct(
        self,
        marker_less_alive: list[tuple[str, str]],
        *,
        analysis_dir: Path | None = None,
        walltime_slack_min: int = 30,
    ) -> tuple[list[tuple[str, str]], list[_ClearedToken]]:
        """Second pass of the stale reconcile: authoritatively classify the marker-less set.

        Three-state classification:
        - sacct State in _SACCT_DEAD_STATES        -> DEAD-stale (reclaim + surface)
        - sacct State present, not in dead set     -> ALIVE (keep as wait-rule)
        - job-id absent from sacct OR blank job-id -> UNKNOWN, resolved by the
          submitted-sentinel mtime-age tiebreak.

        DEAD-classified submitted-sentinels are unlinked in-place. Returns
        ``(still_alive, cleared)`` where ``cleared`` is
        ``(rule_token, job_id, state, reason)`` for the R-STALE surface.
        ONE sacct call regardless of |marker_less_alive|; zero-call no-op
        when the input is empty (the common all-markers case).
        """
        if not marker_less_alive:
            return [], []

        base_dir = analysis_dir if analysis_dir is not None else self.analysis_paths.analysis_dir
        submitted_dir = base_dir / "_status" / "_submitted"
        # Single-slack site (resolves the double-slack hazard): the helper already
        # adds the slack, so pass walltime_slack_min through it ONCE and do NOT add
        # slack again here.
        cap_min = _max_plausible_job_lifetime_min(self.cfg_analysis, slack_min=walltime_slack_min)
        max_plausible_s = cap_min * 60

        job_ids = [j for _, j in marker_less_alive if j]
        states = _sacct_states_batched(job_ids)

        # srun-step job-id-aliasing guard: under 1_job_many_srun_tasks every
        # concurrent srun-step sim records the SAME allocation $SLURM_JOB_ID, so
        # `sacct -X` returns ONE allocation-summary row for N tokens. A terminal
        # allocation State would then mass-classify all N still-running tokens
        # DEAD (empirically confirmed 2026-06-13: a TIMEOUT allocation row is read
        # by every aliased token). For any jobid shared by >=2 tokens, refuse to
        # classify from the shared allocation row — fall through to the mtime-age
        # fail-safe instead. (A step-level `sacct -j` per-token classification would
        # be more precise; this guard is the minimum needed for correctness.)
        _jid_counts = Counter(j for _, j in marker_less_alive if j)
        _aliased_jids = {j for j, c in _jid_counts.items() if c >= 2}

        still_alive: list[tuple[str, str]] = []
        cleared: list[_ClearedToken] = []
        for rule_token, jid in marker_less_alive:
            sentinel = submitted_dir / f"{rule_token}.json"
            row = states.get(jid) if jid else None
            if jid in _aliased_jids:
                # aliased: the single allocation row is not per-token authoritative
                row = None
            if row is not None:
                state, _exit, reason = row
                if state in _SACCT_DEAD_STATES:
                    # EXEMPT-DU: status-flag
                    sentinel.unlink(missing_ok=True)
                    cleared.append(_ClearedToken(rule_token, jid, state, reason))
                else:
                    still_alive.append((rule_token, jid))
                continue
            try:
                age_s = time.time() - sentinel.stat().st_mtime
            except OSError:
                age_s = max_plausible_s + 1
            if age_s >= max_plausible_s:
                # EXEMPT-DU: status-flag
                sentinel.unlink(missing_ok=True)
                cleared.append(_ClearedToken(rule_token, jid or "(no jobid)", "UNKNOWN", "purged/age-exceeded"))
            else:
                still_alive.append((rule_token, jid))
        return still_alive, cleared

    def _tmux_session_is_live(self, session_name: str) -> bool | None:
        """Tri-state tmux-session liveness AS SEEN FROM THIS HOST.

        ``True``  — ``tmux has-session`` returned 0: the session exists here.
        ``False`` — tmux RAN and reported no such session / no server running.
        ``None``  — tmux could not be made to run at all ⇒ UNKNOWN, NOT dead.

        Routed through ``bash -c`` with ``_get_module_load_prefix()`` — the form
        every OTHER tmux call site in this file already uses
        (``_launch_tmux_workflow``, ``_get_snakemake_pid_from_tmux``, the
        cancel/status paths). The liveness gate previously invoked the bare
        ``["tmux", ...]`` argv — the only such site in this file — which is why a
        merely-UNLOADED Lmod tmux module surfaced as a raw ``FileNotFoundError``
        from inside a liveness gate on UVA Rivanna (tmux there is module-gated,
        not absent: ``module load tmux`` yields
        ``/apps/software/standard/core/tmux/3.6a/bin/tmux``).

        Two attempts, prefixed then plain, so BOTH cluster shapes are covered:
        module-gated (the prefixed form answers) and plain-PATH-with-no-tmux-
        modulefile (the prefixed ``module load tmux &&`` short-circuits, the
        plain fallback answers). Only when NO form can run tmux is the answer
        UNKNOWN. Returning ``False`` there instead would convert a loud crash
        into a SILENT false-proceed — strictly worse than the bug being fixed.
        """
        prefix = self._get_module_load_prefix()
        quoted = shlex.quote(session_name)
        attempts = ([f"{prefix}tmux has-session -t {quoted}"] if prefix else []) + [f"tmux has-session -t {quoted}"]
        for cmd in attempts:
            try:
                r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                continue
            if r.returncode == 0:
                return True
            # rc 127 / "command not found" means tmux (or `module`) is
            # unavailable in THIS form — that is not evidence about the session.
            if r.returncode == 127 or "command not found" in f"{r.stderr}".lower():
                continue
            return False
        return None

    def _acquire_reprocess_driver_claim(
        self,
        analysis_dir: Path | None = None,
        *,
        dry_run: bool,
    ) -> str | None:
        """Gate, then CLAIM, before a reprocess facade destroys anything.

        The reprocess facades (``TRITONSWMM_analysis.reprocess`` /
        ``TRITONSWMM_sensitivity_analysis.reprocess``) delete the rendered
        report, the report-feeding plot artifacts, ``_status`` flags, and — on
        ``regenerate_existing`` — the consolidated zarrs, BEFORE they reach
        ``submit_reprocess_workflow``, where the orchestrator-liveness gate
        used to live. A gate that can REFUSE therefore ruled only AFTER the
        artifacts it exists to protect were already gone. Measured 2026-08-16
        on the UVA ``benchmarking_cpu_uva`` arm: ``hhemt reprocess --start-with
        render`` wrote ``Snakefile.reprocess``, deleted ``analysis_report.zip``,
        and only then hit the gate and returned rc=1, leaving zero
        ``analysis_report.*`` anywhere under the scratch base.

        Gate and claim are ONE step, not two. Hoisting only the read-only gate
        would leave the refusal reachable after destruction whenever a second
        driver appears between the hoisted check and the builder's own claim at
        ``submit_reprocess_workflow`` — a window that spans the whole
        destructive body, including a SLURM ``submit_reprocess_delete_workflow``
        round-trip. Writing the self-sentinel HERE closes it: from this call
        until the builder releases it, no other reprocess passes its own gate.

        Returns the claimed ``driver_id``, or ``None`` when ``dry_run`` — a dry
        run submits nothing and writes no zarr, and the existing ``if not
        dry_run`` gates in ``submit_reprocess_workflow`` and
        ``submit_static_plots_workflow`` already place dry runs outside this
        concurrency protocol.

        Raises ``WorkflowError`` when a live-or-indeterminate driver exists.
        """
        import os

        from hhemt import orchestrator_sentinels as _osent

        if dry_run:
            return None
        base = analysis_dir if analysis_dir is not None else self.analysis_paths.analysis_dir
        # Same-process re-entry. A prior reprocess in THIS interpreter that
        # raised before submit_reprocess_workflow adopted its claim leaves a
        # sentinel whose pid is still alive (ours), which the gate classifies
        # ALIVE and refuses on. Release our own stale claim first: it is
        # provably not another driver, because we recorded it ourselves. The
        # attribute is cleared on adoption, so this NEVER fires for a detached
        # reprocess whose sentinel the builder deliberately left behind.
        prior = getattr(self, "_reprocess_claim_driver_id", None)
        if prior is not None:
            _osent.remove_orchestrator_sentinel(base, prior)
            self._reprocess_claim_driver_id = None
        driver_id = _osent.new_driver_id()
        gate_err = self._orchestrator_liveness_gate(analysis_dir=base, exclude_driver_id=driver_id)
        if gate_err is not None:
            raise gate_err
        # Same shape the builder writes today: mode="local"/pid=os.getpid().
        # reprocess never allocates its own tmux/sbatch driver, so it never
        # produces a tmux/sbatch self-sentinel.
        _osent.write_orchestrator_sentinel(
            base,
            driver_id=driver_id,
            workflow_submission_mode="local",
            pid=os.getpid(),
        )
        self._reprocess_claim_driver_id = driver_id
        return driver_id

    def _acquire_submit_driver_claim(
        self,
        analysis_dir: Path | None = None,
        *,
        workflow_submission_mode: str,
        dry_run: bool,
        override_live_driver: str | None = None,
    ) -> str | None:
        """Gate, then CLAIM, before run()/submit_workflow() launches a driver.

        The submit path has WRITTEN an orchestrator sentinel since the reprocess
        concurrency gate was introduced, and has never READ one. Writing is not
        gating: every ``_orchestrator_liveness_gate`` call site was a reprocess
        or static-plots entry, so two ``run()`` drivers stacked on one analysis
        tree with nothing refusing. Measured 2026-08-31 on the
        ``norfolk_stochastic`` arm: three drivers stacked. The at-most-once SIM
        guard HELD -- the second driver's reconcile emitted 11,394 ``wait_for_``
        rules instead of run rules and zero duplicate simulations were
        dispatched -- but the second driver OVERWROTE the shared ``Snakefile``,
        and a healthy driver was twice diagnosed dead by an operator with no
        instrument to consult.

        Gate and claim are ONE step, for the reason
        ``_acquire_reprocess_driver_claim`` states directly above: a read-only
        gate hoisted apart from its claim leaves a window in which a second
        driver appears between the check and the write. This is that method's
        sibling. Two differences, both deliberate: the submit path records its
        REAL ``workflow_submission_mode`` (so the gate's sacct/tmux arms can
        probe it once enriched) rather than a synthetic ``local``; and it
        accepts a per-invocation operator assertion.

        ``override_live_driver`` is an ASSERTION, not a force flag. The operator
        names the exact ``driver_id`` they determined is dead; that one sentinel
        is reclaimed, and any OTHER live-or-indeterminate driver still refuses.
        A bare boolean was rejected because the failure mode this gate exists to
        prevent IS an operator who believes a live driver is dead, and a flag
        requiring no evidence is passed by exactly that operator. The decisive
        property is that the id CANNOT BE TYPED WITHOUT READING A SENTINEL,
        which makes it a positive identification rather than an assertion --
        the same discipline this project imposes on ``scancel`` and on ``kill``
        (name the thing you are acting on; never filter around it). A typo'd id
        RAISES rather than no-ops: an unmatched assertion that silently
        proceeded would read to the operator as an override that was honoured,
        the same class of false signal as the defect.

        Returns ``None`` on ``dry_run`` -- a dry run submits nothing, allocates
        nothing and writes no zarr, mirroring the ``if not dry_run`` sentinel
        suppression already at both facades and the carve-out
        ``_acquire_reprocess_driver_claim`` makes. A dry run DOES still write a
        Snakefile; that is handled by ``_resolve_snakefile_path`` (which routes
        a rehearsal to ``Snakefile.dryrun`` rather than displacing the live
        one) and ``_write_snakefile_atomic``, NOT by this gate.

        Raises ``WorkflowError`` when a live-or-indeterminate driver exists.
        """
        from hhemt import orchestrator_sentinels as _osent

        if dry_run:
            return None
        base = analysis_dir if analysis_dir is not None else self.analysis_paths.analysis_dir
        if override_live_driver:
            # Reclaim the named sentinel BEFORE gating, rather than passing it to
            # exclude_driver_id. exclude_driver_id would leave the file on disk to be
            # re-encountered by the NEXT submit, so the assertion would have to be
            # repeated indefinitely; unlinking records the assertion as an act.
            target = _osent.orchestrator_dir(base) / f"{override_live_driver}.json"
            if not target.exists():
                raise WorkflowError(
                    phase="submit pre-submission orchestrator-liveness gate",
                    return_code=1,
                    stderr=(
                        f"override_live_driver={override_live_driver!r} names no sentinel under "
                        f"{_osent.orchestrator_dir(base)}. The assertion must name an existing "
                        "driver_id exactly -- read it from the `driver_id` field of a *.json "
                        "there, or run hpc/sentinel_ops/report_sentinel_state.py. Refusing "
                        "rather than proceeding: a typo'd assertion that silently no-opped "
                        "would read as an override that was honoured."
                    ),
                )
            # EXEMPT-DU: status-flag
            target.unlink(missing_ok=True)
            print(
                f"[orchestrator-gate] operator asserted driver {override_live_driver} dead; reclaimed {target}",
                file=sys.stderr,
                flush=True,
            )
        driver_id = _osent.new_driver_id()
        gate_err = self._orchestrator_liveness_gate(
            analysis_dir=base, exclude_driver_id=driver_id, phase_label="submit"
        )
        if gate_err is not None:
            raise WorkflowError(
                phase=gate_err.phase,
                return_code=1,
                stderr=(
                    f"{gate_err.stderr}\n\n"
                    "NEXT STEPS, in order of preference:\n"
                    "  1. Run hpc/sentinel_ops/report_sentinel_state.py --analysis-dir <dir>. "
                    "It names each sentinel's ORIGIN HOST.\n"
                    "  2. Resolve the RECORDED JOB ID from that report (`slurm_jobid`) against SLURM "
                    "itself: `squeue -j <jobid>` for a live row, then `sacct -X -j <jobid> "
                    "--format=JobID,State,NodeList` for what ran and where. A terminal State with "
                    "no live row means the driver is gone: take rung 5.\n"
                    "  3. No recorded job id? Measure the ORIGIN HOST's class BEFORE choosing a "
                    "remedy: `scontrol show node <origin host>` and read its `Partitions=` field. "
                    "A NON-EMPTY `Partitions=` means a COMPUTE node, where cross-node ssh is closed "
                    "and rung 4 is UNREACHABLE BY CONSTRUCTION; an ABSENT field means a LOGIN "
                    "node. A hostname pattern cannot settle this: login and compute nodes share "
                    "one prefix, so the field is the only discriminator.\n"
                    "  4. LOGIN node only: ssh to that origin host (ssh to the cluster "
                    "load-balances, so retry until `hostname` matches) and re-run "
                    "hpc/sentinel_ops/report_sentinel_state.py there. The probe is host-local; "
                    "from the origin host it returns a real answer and NO assertion is needed.\n"
                    "  5. Only if rungs 1-4 cannot answer, and only after determining the driver "
                    "is gone, pass override_live_driver='<driver_id>' "
                    "(CLI: --override-live-driver) naming that exact driver.\n"
                    "An unresolved driver is NOT a dead driver. On 2026-08-31 that inference "
                    "was made twice about a healthy driver holding 1,004 real simulations."
                ),
            )
        _osent.write_orchestrator_sentinel(
            base,
            driver_id=driver_id,
            workflow_submission_mode=workflow_submission_mode,
        )
        return driver_id

    def _orchestrator_liveness_gate(
        self,
        analysis_dir: Path | None = None,
        *,
        exclude_driver_id: str | None = None,
        phase_label: str = "reprocess",
    ) -> "WorkflowError | None":
        """Return a WorkflowError if a LIVE-or-INDETERMINATE orchestration driver
        exists for this analysis, else None. Reclaims dead/stale sentinels in
        passing.

        Default-safe: no ``_orchestrator/`` sentinels ⇒ returns None (proceed).
        ``exclude_driver_id`` skips the caller's own self-sentinel (reprocess).

        TRI-STATE classification (the load-bearing contract). Each sentinel is
        classified ALIVE / DEAD / UNKNOWN, never just alive-or-dead:

        * ALIVE   ⇒ block.
        * DEAD    ⇒ reclaim the sentinel and proceed.
        * UNKNOWN ⇒ hold-alive (block), BOUNDED by an mtime-age fail-safe at
          ``_max_plausible_job_lifetime_min`` so an unanswerable sentinel can
          never block forever.

        UNKNOWN is produced by (a) a foreign origin ``hostname``, FOR THE
        HOST-LOCAL PROBES ONLY — ``ps -p`` and ``tmux has-session`` are host-local
        (the tmux socket ``/tmp/tmux-{uid}/default`` is node-local), so cross-host
        liveness is STRUCTURALLY unknowable to them, not merely unreliable. (a) is
        NOT universal: the two job-id arms are host-agnostic and are tested FIRST,
        so a record that carries a job id is classified by its machine-wide answer
        whatever its origin host, and lands in (f) rather than (a) when that answer
        is not live. Pre-(f) such a record resolved DEAD and never appeared in this
        enumeration at all; adding (f) is what makes (a)'s scope worth stating.
        Then (b) a legacy sentinel
        with no recorded ``hostname``, where a negative local probe means "not
        alive HERE", which is not "not alive"; (c) an identity field that has not
        been enriched yet (``tmux_session_name``/``slurm_jobid`` still null
        between ``write_orchestrator_sentinel`` and
        ``enrich_orchestrator_sentinel`` — a SAME-HOST window spanning the whole
        of ``submit_workflow()``); (d) tmux unavailable; (e) an unrecognized
        mode; (f) a job id that ``squeue`` reported NOT live and that the
        corroborating second query could NOT confirm — no ``sacct`` row, a purged
        accounting record, or an absent/timed-out ``sacct``. (f) is NOT a
        host-local gap: there the sentinel WAS probed from this host and the
        probe DID answer, and it is :func:`_corroborate_not_live`'s ``"unknown"``
        that resolves the arm to ``alive = None``. The enumeration is BOUNDED —
        it quantifies over this method's own parts — so a new arm cause adds a
        part here rather than leaving the sentence short by one.

        The historical two-valued form collapsed EVERY one of those into DEAD,
        reclaiming a live driver's sentinel and proceeding — the exact
        unarbitrated concurrent consolidate-zarr write this gate exists to
        prevent. This mirrors ``_classify_stale_via_sacct`` (same file, directly
        above): refuse to classify from an unanswerable probe, fall through to
        the mtime-age fail-safe.

        Reuses ``_slurm_job_is_live`` (jobid arm, host-agnostic) and the
        cancel_workflow ps/tmux probe family — no new liveness PRIMITIVE is
        authored; ``_tmux_session_is_live`` only wraps the existing tmux
        probe in this file's own ``bash -c`` + module-load-prefix idiom.
        """
        import os
        import subprocess

        from hhemt.orchestrator_sentinels import (
            read_orchestrator_sentinels,
        )

        base = analysis_dir if analysis_dir is not None else self.analysis_paths.analysis_dir
        sentinels = [s for s in read_orchestrator_sentinels(base) if s.get("driver_id") != exclude_driver_id]
        if not sentinels:
            return None  # default-safe: no sentinel ⇒ proceed

        this_host = socket.gethostname()
        # Same bound the UNKNOWN bucket of _classify_stale_via_sacct uses (the
        # wait-rule poll cap does not use it). NOT a new tunable.
        max_plausible_s = _max_plausible_job_lifetime_min(self.cfg_analysis) * 60

        live: list[str] = []
        for s in sentinels:
            mode = s.get("workflow_submission_mode")
            path = Path(s["_path"])
            origin_host = s.get("hostname")  # None on a pre-hostname legacy sentinel
            same_host = origin_host is not None and origin_host == this_host
            # True = evidence-ALIVE, False = evidence-DEAD, None = UNKNOWN.
            alive: bool | None
            jobid = s.get("slurm_jobid") or ""
            # The D1 corroboration is owed only where a PROBE ANSWERED "not live".
            # It is NOT owed where a branch INFERS death from a shared allocation id
            # (the requeue carve-out below — corroborating it would re-refuse a
            # genuine SLURM requeue), and not where no query answered at all (an
            # unanswerable probe is already UNKNOWN and the mtime tier bounds it).
            owes_corroboration = False
            # WHY this record is UNKNOWN, decided by the BRANCH that produced it and
            # never inferred downstream from the record's own fields. It is emitted in
            # the held listing so the operator is told the cause instead of matching
            # their record against a prose enumeration. The default covers every
            # remaining "written but not yet enriched" shape; each branch below
            # overrides it where the cause is different.
            unknown_cause = "unenriched"
            if mode == "1_job_many_srun_tasks":
                # HOST-AGNOSTIC arm — SLURM is cluster-wide, so this arm is
                # deliberately checked FIRST and is exempt from the same-host
                # precondition below. Use the direct liveness primitive — NOT
                # _classify_stale_via_sacct, which resolves its sentinel path under
                # _status/_submitted/{token}.json and, on an UNKNOWN (sacct-lagging)
                # jobid, mtime-tiebreaks against that NON-EXISTENT _orchestrator path
                # -> OSError -> always-DEAD, a false-proceed against a live single-job
                # driver. _slurm_job_is_live has no _submitted/-path coupling.
                # A null (not-yet-enriched) jobid is UNKNOWN, never DEAD.
                alive = _slurm_job_is_live(jobid) if jobid else None
                # THIS arm has no try/except, while the sibling job-id arm does. That
                # asymmetry is why the corroboration sits OUTSIDE the dispatch chain
                # rather than inside either arm's guard: whichever exception posture
                # an arm has, the corroboration is reached identically.
                owes_corroboration = alive is False
            elif jobid and (origin_host is None or not same_host):
                # SECOND host-agnostic arm, and its GUARD is the whole design.
                # write_orchestrator_sentinel stamps $SLURM_JOB_ID at write time for
                # any NON-"local" driver, so a batch_job driver hosted in an sbatch
                # now records a cluster-resolvable id. Without this arm such a
                # sentinel fell to the foreign-host branch below — its origin is a
                # COMPUTE node, so same_host is false on any later resume — and was
                # held UNKNOWN to the mtime-age cap with tmux_session_name never read.
                # Measured 2026-09-13 on norfolk_stochastic_multimodel: one such
                # sentinel blocked a resume for the full 4350-min cap.
                #
                # `origin_host is None or not same_host` is NOT tidiness. It keeps this
                # arm from preempting the `mode == "local"` ps -p arm below, which is
                # the DOCUMENTED reclaim path for the detached reprocess/static-plots
                # self-sentinels (:7081 says so; :7083/:7308/:7676/:10943 all write
                # mode="local"/pid=os.getpid(); the slurm reprocess arm Popens with
                # start_new_session=True at :7142 and sets remove_self_sentinel=False
                # at :7156). A same-host pid probe is a DIRECT measurement of that
                # driver; an enclosing-allocation jobid is only a proxy, so the direct
                # probe must win wherever it can answer.
                my_jobid = os.environ.get("SLURM_JOB_ID") or ""
                if mode in ("batch_job", "tmux") and my_jobid and jobid == my_jobid:
                    # Written by a PRIOR invocation inside MY OWN allocation. A SLURM
                    # requeue (JobRequeue=1 on UVA) re-runs the batch script from the
                    # top and KEEPS the job id, so without this the recorded jobid
                    # reads ALIVE and the requeue — the RECOVERY path these campaigns
                    # rely on — would be refused. Restricted to the DETACHED modes: for
                    # a "local" sentinel the premise "the script runs serially, so that
                    # driver has already returned" is FALSE, because it may be a live
                    # detached Popen reprocess started earlier in this same allocation.
                    alive = False
                    # DELIBERATELY NOT CORROBORATED. This DEAD verdict is an
                    # INFERENCE from a shared allocation id, not a probe's "not
                    # running" answer, so D1's corroboration does not apply to it:
                    # asking a second query here would re-REFUSE the SLURM requeue
                    # that this carve-out exists to admit. `owes_corroboration`
                    # stays False on this branch.
                else:
                    try:
                        alive = _slurm_job_is_live(jobid)
                    except OSError:
                        # No squeue on this host. The arm above is
                        # 1_job_many_srun_tasks-only and therefore SLURM-by-construction;
                        # this one is not, and _slurm_job_is_live catches only
                        # TimeoutExpired, so an absent squeue would raise out of a
                        # classifier whose entire contract is tri-state. UNKNOWN is the
                        # correct answer and the age fail-safe already bounds it.
                        alive = None
                        unknown_cause = "squeue-unavailable"
                    owes_corroboration = alive is False
            elif origin_host is not None and not same_host:
                # FOREIGN ORIGIN HOST: the host-local probes cannot answer HERE.
                # Do not run them; answer UNKNOWN and let the age fail-safe bound it.
                alive = None
                # "Cannot answer HERE" is only a HOST-LOCAL gap when a host-local
                # probe could answer THERE. This branch guarantees no recorded job id
                # (a job id would have taken the arm above), so the remaining identity
                # is a pid or a tmux session name — and which of those is a probe
                # depends on the MODE, because each mode arm reads its own field.
                # A record with nothing its own mode can probe has no probe on ANY
                # host, so sending the operator to the origin host is advice that
                # cannot resolve it; that record's cause is the unenriched one, which
                # the same mode arm assigns it the moment it is same-host.
                _probe_on_origin = (mode == "local" and s.get("pid")) or (
                    mode in ("tmux", "batch_job") and s.get("tmux_session_name")
                )
                if _probe_on_origin:
                    unknown_cause = "host-local"
            elif mode == "local":
                pid = s.get("pid")
                if not pid:
                    alive = None
                else:
                    probe = subprocess.run(["ps", "-p", str(pid)], capture_output=True).returncode == 0
                    # A NEGATIVE host-local probe is DEAD *evidence* only when the
                    # sentinel is KNOWN-same-host. On a legacy sentinel with no
                    # recorded hostname it only means "not alive HERE". A POSITIVE
                    # probe is honored regardless (erring ALIVE is the safe
                    # direction; PID-reuse false-ALIVE is bounded by the age cap).
                    alive = True if probe else (False if same_host else None)
                    if not probe and not same_host:
                        # Dead pid here is not dead evidence: the origin is elsewhere
                        # or unrecorded, so `ps -p` only means "not alive HERE".
                        unknown_cause = "host-local"
            elif mode in ("tmux", "batch_job"):
                session = s.get("tmux_session_name")
                if not session:
                    # Written but not yet enriched: a LIVE batch_job driver looks
                    # exactly like this for the whole of submit_workflow().
                    alive = None
                else:
                    probe = self._tmux_session_is_live(session)
                    alive = None if probe is None else (True if probe else (False if same_host else None))
                    if probe is None:
                        # tmux RAN and could not answer (typically the binary is not on
                        # PATH on this host). A DIFFERENT cause from a dead session.
                        unknown_cause = "tmux-unavailable"
                    elif not probe and not same_host:
                        unknown_cause = "host-local"
            else:
                # Unrecognized driver record: do not silently proceed against it.
                alive = None

            if owes_corroboration:
                # D1: a "not live" squeue answer is confirmed by a SECOND, separate
                # query before either host-agnostic arm may reclaim this sentinel.
                # squeue silence is equally what an aged-out accounting record looks
                # like, so a bare not-live answer is not evidence of death. Only a
                # terminal accounting row resolves the sentinel on the probe's own
                # verdict. The three answers resolve HERE as:
                #
                #   "dead"    -> evidence-DEAD; reclaim, exactly as before.
                #   "alive"   -> evidence-ALIVE; block, and the listing says so with
                #                a DIRECT measurement rather than an inability to
                #                answer.
                #   "unknown" -> UNKNOWN; held, bounded by the gate's EXISTING
                #                mtime-age fail-safe at the foot of this loop. NO
                #                second bound is added here — the fail-safe is already
                #                the single tier for an unanswerable record, and a
                #                second one would duplicate the fail-safe.
                try:
                    verdict = _corroborate_not_live(jobid)
                except OSError:
                    # The corroborator's docstring says it never raises, but
                    # _sacct_states_batched catches only TimeoutExpired and
                    # FileNotFoundError, so any other OSError would escape a
                    # classifier whose entire contract is tri-state — and this
                    # call is the only remaining place IN THIS GATE an OSError
                    # from the accounting query can land, because the first
                    # query's probe absorbs its own launch OSErrors and answers
                    # NOT-KNOWN. Outside this gate the same corroborator is
                    # called from _recover_inflight_via_comment and from
                    # _classify_live_sentinels with no such guard.
                    # Resolve it to the corroborator's own NOT-KNOWN instead.
                    verdict = "unknown"
                if verdict == "alive":
                    alive = True
                elif verdict == "unknown":
                    alive = None
                    unknown_cause = "corroborated-hold"

            if alive:
                live.append(f"{s.get('driver_id')} (mode={mode}, host={origin_host or 'unrecorded'}, liveness=ALIVE)")
                continue

            if alive is None:
                # UNKNOWN -> hold-alive, BOUNDED by the mtime-age fail-safe so an
                # unanswerable sentinel cannot block forever.
                try:
                    age_s = time.time() - path.stat().st_mtime
                except OSError:
                    age_s = max_plausible_s + 1
                if age_s < max_plausible_s:
                    live.append(
                        f"{s.get('driver_id')} (mode={mode}, host={origin_host or 'unrecorded'}, "
                        f"liveness=UNKNOWN/held ({unknown_cause}) {int(age_s // 60)}min < "
                        f"{int(max_plausible_s // 60)}min cap, sentinel={path})"
                    )
                    continue
                reason = "UNKNOWN/age-exceeded"
            else:
                reason = "dead-on-evidence"

            # EXEMPT-DU: status-flag
            path.unlink(missing_ok=True)  # reclaim dead/stale
            print(
                f"[orchestrator-gate] reclaimed sentinel {s.get('driver_id')} "
                f"(mode={mode}, host={origin_host or 'unrecorded'}, {reason}) at {path}",
                file=sys.stderr,
                flush=True,
            )

        if live:
            return WorkflowError(
                phase=f"{phase_label} pre-submission orchestrator-liveness gate",
                return_code=1,
                stderr=(
                    f"Refusing {phase_label}: a live-or-indeterminate orchestration driver "
                    f"for this analysis exists ({'; '.join(live)}). A {phase_label} coexists "
                    "with queued/running SLURM sim workers but must not run concurrently with a "
                    "live run()/reprocess DRIVER (unarbitrated concurrent consolidate-zarr "
                    "write). Entries marked liveness=UNKNOWN/held carry their CAUSE in "
                    "parentheses. The cause is decided by the gate's own branch, not "
                    "inferred from host= — a record's origin host does not settle it, "
                    "because the job-id arms are host-agnostic and are tested first. "
                    "Resolve by the cause named on the entry:\n"
                    "  corroborated-hold — squeue answered NOT live for the recorded job "
                    "id and the corroborating `sacct` query could not confirm it (no "
                    "accounting row, a purged record, an absent or timed-out `sacct`). "
                    "The probe DID answer from this host, so re-running elsewhere will not "
                    "change the answer. Wait: the second query resolves as soon as the "
                    "accounting record catches up, and a genuinely dead job is then "
                    "reclaimed automatically.\n"
                    "  squeue-unavailable — the first query could not run here (no "
                    "`squeue` on PATH). Run the gate on a host that has SLURM available, "
                    "or wait for the cap.\n"
                    "  tmux-unavailable — tmux could not be run here. On an Lmod cluster "
                    "try `module load tmux` on this host and re-run; otherwise wait for "
                    "the cap.\n"
                    "  host-local — a host-local probe (`ps -p` or `tmux has-session`) "
                    "could not answer because the sentinel's origin differs from this "
                    "host or its origin was never recorded. Re-run from the origin host so "
                    "the probe can answer; if host= is `unrecorded` there is no origin "
                    "host to re-run from.\n"
                    "  unenriched — the sentinel was written but its identity has not been "
                    "enriched yet (no pid, no tmux session name, or no recorded job id), "
                    "or its mode= is unrecognized. These resolve on their own as "
                    "submit_workflow() proceeds.\n"
                    "Every cause is bounded by the lifetime cap: the entry is reclaimed "
                    "automatically once it exceeds the max plausible driver lifetime shown "
                    "above. For any cause, once you have independently confirmed the "
                    "driver is gone, deleting the named sentinel file is the direct remedy."
                ),
            )
        return None

    def _emit_wait_for_sim_rule_block(
        self,
        *,
        rule_token: str,
        flag_output_path: str,
        run_rule_inputs: list[str],
        wait_walltime_cap_min: int,
        analysis_dir_override: str | None = None,
        extra_output_paths: list[str] | None = None,
    ) -> str:
        """Emit a Snakemake rule body that waits on the original SLURM job's
        completion-marker write, in place of a normal ``rule run_*`` block.

        The wait-rule:

        - Is declared local via the Snakefile's ``localrules: wait_for_*``
          preamble entry so it runs as a Snakemake-local task (no sbatch).
        - Declares ``output:`` matching the run-rule's flag path exactly.
        - Declares ``input:`` as the run-rule's input set (a superset is
          permitted; here the equal set satisfies the superset constraint),
          ensuring downstream rules' INPUT trigger does not fire spuriously
          after wait -> run transitions on subsequent driver invocations.
        - Polls ``_status/_completed/{rule_token}.json`` and
          ``_status/_failed/{rule_token}.json`` from its ``shell:`` body — NOT
          from ``input:`` — so the INPUT trigger does not see markers as
          load-bearing dependencies.
        - Exits 0 on ``_completed/`` marker presence. The original SLURM
          job's runner already wrote ``flag_output_path`` before its
          ``try/finally`` wrote the ``_completed/`` marker, so by the time the
          wait-rule observes the marker the flag is already on disk and
          Snakemake's output check passes. The wait-rule does NOT write the
          flag itself (preserves the "completion flag is written exactly
          once, by the original worker" contract).
        - Exits 1 on ``_failed/`` marker presence (propagating failure to
          Snakemake's standard error handling).
        - Exits 1 after ``wait_walltime_cap_min`` minutes if neither marker
          appears.

        Deliberately emits no ``conda:`` directive — the shell uses an
        absolute ``{python_exe} -m hhemt.wait_for_sentinel_runner``
        so it runs in the driver's interpreter (the poll loop has no
        analysis-env dependency).

        ``analysis_dir_override`` sets the ``--analysis-dir`` the wait-runner
        polls. The multisim path leaves it ``None`` (markers live under the
        single master ``analysis_dir``). The sensitivity path MUST pass the
        per-member dir (``master/members/{analysis_id}``) because
        ``run_simulation_runner`` writes sensitivity markers under the sub
        analysis's own ``analysis_dir`` (written by
        ``sensitivity_analysis.consolidate_outputs``), not the
        master dir — without the override the wait-runner would poll the wrong
        directory and always hit the walltime cap.

        """
        sanitized = _sanitize_rule_name(rule_token)
        inputs_block = "\n        ".join(f'"{p}",' for p in sorted(set(run_rule_inputs)))
        analysis_dir = (
            analysis_dir_override if analysis_dir_override is not None else str(self.analysis_paths.analysis_dir)
        )
        python_exe = self.python_executable
        # Snakemake `localrules:` takes literal rule names (not globs) and is
        # additive across statements (docs § Local Rules). Emit a concrete
        # per-rule localrules line so the wait-rule runs on the host node
        # rather than being submitted to SLURM. A `wait_for_*` glob does NOT
        # work — it would be read as a literal (nonexistent) rule name.
        return (
            f"localrules: wait_for_{sanitized}\n\n"
            f"rule wait_for_{sanitized}:\n"
            f"    input:\n"
            f"        {inputs_block}\n"
            f"    output:\n"
            f'        "{flag_output_path}"\n' + "".join(f'        "{p}"\n' for p in (extra_output_paths or [])) +
            # Fail-fast: a wait-rule observing a _failed/ marker means the original
            # sim died; re-polling cannot change that. retries: 0 keeps the wait-rule
            # from inheriting the global restart-times baseline (= hpc_restart_times_other)
            # and re-dispatching the poll-runner. Correctness, not just cost.
            f"    retries: 0\n"
            f"    resources: cpus_per_task=1, mem_mb=100\n"
            f"    shell:\n"
            f'        "{python_exe} -m hhemt.wait_for_sentinel_runner "\n'
            f'        "--rule-token {rule_token} "\n'
            f'        "--flag-output {{output[0]}} "\n'
            f'        "--analysis-dir {analysis_dir} "\n'
            f'        "--max-wait-minutes {wait_walltime_cap_min}"\n\n'
        )

    def _pre_delete_guards(
        self,
        *,
        override_in_flight: bool,
        snakefile_name: str = "Snakefile.delete",
        working_subdir: str = ".snakemake_delete",
    ) -> None:
        """Entry guard for the distributed delete workflow.

        Mirrors :meth:`_pre_snakemake_invocation_guards` but for the delete
        path: (1) lock-check scoped to ``analysis_dir/.snakemake_delete/`` so
        a stale Snakemake lock from a prior aborted delete attempt is
        surfaced before resubmit; (2) sentinel classification via
        :meth:`_classify_live_sentinels` (no reclaim — the delete workflow
        owns sentinel cleanup); (3) ``--comment``-based sacct recovery via
        :meth:`_recover_inflight_via_comment` so the lost-sentinel window
        does not silently admit a delete against a live analysis. Refuses
        with :class:`ConfigurationError` when any live job is detected and
        ``override_in_flight`` is False.

        """
        analysis_dir = self.analysis_paths.analysis_dir

        # (1) Lock-check scoped to the (parametrized) delete namespace.
        # Defaults preserve analysis.delete()'s Snakefile.delete + .snakemake_delete/;
        # the scoped reprocess-delete path passes Snakefile.reprocess_delete +
        # .snakemake_reprocess_delete/ so the guard inspects the correct lock dir
        # (without this the guard would gate on the wrong namespace).
        snakefile_delete = analysis_dir / snakefile_name
        if snakefile_delete.exists():
            self._check_and_clear_snakemake_lock(
                snakefile_delete,
                dry_run=False,
                verbose=True,
                working_dir=analysis_dir / working_subdir,
            )

        # (2) Sentinel classification (no reclaim — destructive sentinel
        # cleanup belongs to the delete-consolidation runner, not the
        # preflight guard).
        submitted_dir = analysis_dir / "_status" / "_submitted"
        sentinels = sorted(submitted_dir.glob("*.json")) if submitted_dir.exists() else []
        alive = self._classify_live_sentinels(sentinels, reclaim_dead=False)

        # (2b) Sweep _status/_queued/ too (mechanism b): a still-PENDING sim
        # (SLURM-accepted, worker not yet started, so no _submitted/ sentinel) is
        # in-flight and must block a delete exactly like a running sim. Presence-only
        # (no reclaim — consistent with the no-reclaim stance of (2); a stale orphan
        # _queued/ is aged out by the run-path reconcile's mtime fail-safe, or the
        # operator passes override_in_flight — no RESULT-file cleanup here; sentinels of
        # provably-dead or never-submitted jobs ARE unlinked by the shared classifier).
        queued_dir = analysis_dir / "_status" / "_queued"
        if queued_dir.is_dir():
            # The SAME classifier as the run-path reconcile — re-keys from
            # the tmux log, drops planned-never-submitted tokens, sacct/squeue-classifies the
            # rest, ages out the remainder. A guard that refused a tree nobody could resume
            # (10,884 planned-only sentinels, 2026-09-12) is a guard that is always overridden.
            _pending = [
                p.stem
                for p in sorted(queued_dir.glob("*.json"))
                if not any(
                    (analysis_dir / "_status" / d / f"{p.stem}.json").exists()
                    for d in ("_submitted", "_completed", "_failed")
                )
            ]
            alive += self._recover_pending_from_queued(_pending, analysis_dir)

        # (3) Comment-recovery for the lost-sentinel window.
        alive += self._recover_inflight_via_comment(known_jobids={j for _, j in alive})

        if alive and not override_in_flight:
            live_jids = sorted({j for _, j in alive if j})  # held-on-presence tokens carry "" — not a jobid
            raise ConfigurationError(
                field="analysis.delete()",
                message=(
                    f"Refusing to delete analysis_dir while {len(live_jids)} "
                    f"simulation jobs are still live in SLURM: {live_jids}. "
                    f"Cancel via `scancel {' '.join(str(j) for j in live_jids)}` "
                    f"and retry, or pass `override_in_flight=True` (Python) "
                    f"or `--override-in-flight` (CLI) to proceed."
                ),
                config_path=str(submitted_dir),
            )
        if alive and override_in_flight:
            live_jids = sorted({j for _, j in alive if j})  # held-on-presence tokens carry "" — not a jobid
            print(
                f"[delete] override_in_flight=True — proceeding despite {len(live_jids)} live SLURM jobs: {live_jids}",
                flush=True,
            )

    # Delete-rule resources. Delete rules are CPU-only filesystem work, so under
    # `--executor slurm` they must target the CPU processing partition — exactly
    # like the report-tail plot rules (see `RuleEmissionContext.report_tail_slurm_partition`
    # and its consumer in _emit_plot_rule). Without an explicit slurm_partition they inherit
    # `default-resources`' slurm_partition={hpc_ensemble_partition} (set in
    # generate_snakemake_config),
    # which is the GPU ensemble partition, and are submitted with ZERO GRES —
    # rejected at sbatch on a GPU-only partition. Observed 2026-07-20: 112
    # uniform `Error in rule delete_member_reprocess` failures on
    # gpu-a6000. Empty partition (local mode, or an unset processing partition)
    # emits NO slurm_partition key — byte-identical to the pre-fix literal, so
    # local-mode Snakefiles are unchanged.
    #
    # NOTE this does NOT route through _build_resource_block. The reason once given
    # here -- that a non-local config could omit hpc_setup_and_analysis_processing_partition,
    # so the helper's raise on a None partition would break analysis.delete() -- no
    # longer holds: the analysis config now declares that field required for both HPC
    # methods, so such a config does not load. What the helper would still change is the
    # emitted rule text: it always writes a slurm_partition key (the literal "None" for
    # an unset partition in local mode, where this method writes no key) and its own
    # resource keys, so routing here would change the delete rules every mode emits.
    # Converging on it is a separate change.
    def _delete_rule_resources(self) -> str:
        partition = (
            str(self.cfg_analysis.hpc_setup_and_analysis_processing_partition or "")
            if self.cfg_analysis.multi_sim_run_method != "local"
            else ""
        )
        partition_kv = f'slurm_partition="{partition}", ' if partition else ""
        return f"    resources: {partition_kv}cpus_per_task=1, mem_mb=4096, runtime=120\n"

    def _build_delete_snakefile_content(self) -> str:
        """Build the non-sensitivity delete Snakefile content.

        Uses absolute paths in rule outputs so resolution is robust regardless
        of Snakemake's ``--directory`` flag.
        """
        from hhemt.scenario import compute_event_id_slug

        analysis_dir = str(self.analysis_paths.analysis_dir)
        python_exe = self.python_executable

        # Per-scenario delete rules. Snakemake rule names must be valid Python
        # identifiers (no dots / hyphens / spaces), so the event_id slug is
        # sanitized for the rule name only; the file-path interpolations keep
        # the original event_id so flag paths match what
        # `_enumerate_expected_delete_sentinels` produces.
        rules = []
        per_scenario_flags = []
        for i in range(len(self.analysis.df_sims)):
            event_id = compute_event_id_slug(self.analysis._retrieve_weather_indexer_using_integer_index(i))
            rule_name_slug = event_id.replace(".", "_").replace("-", "_")
            flag = f"{analysis_dir}/_status/_deleting/scenario_evt-{event_id}.flag"
            per_scenario_flags.append(flag)
            rules.append(
                f"rule delete_scenario_{rule_name_slug}:\n"
                f"    output:\n"
                f'        "{flag}"\n'
                f"{self._delete_rule_resources()}"
                f"    shell:\n"
                f'        "{python_exe} -m hhemt.delete_scenario_runner "\n'
                f'        "--event-id {event_id} "\n'
                f'        "--analysis-dir {analysis_dir}"\n\n'
            )

        consolidation_flag = f"{analysis_dir}/_status/_deleting/analysis_consolidation.flag"
        consolidation_inputs = ",\n        ".join(f'"{f}"' for f in per_scenario_flags)
        rules.append(
            f"rule delete_analysis_consolidation:\n"
            f"    input:\n"
            f"        {consolidation_inputs if per_scenario_flags else ''}\n"
            f"    output:\n"
            f'        "{consolidation_flag}"\n'
            f"{self._delete_rule_resources()}"
            f"    shell:\n"
            f'        "{python_exe} -m hhemt.delete_consolidation_runner "\n'
            f'        "--analysis-dir {analysis_dir}"\n\n'
        )

        rule_all = f'rule all:\n    input:\n        "{consolidation_flag}"\n\n'
        return rule_all + "".join(rules)

    def _build_delete_sensitivity_snakefile_content(self, member_ids: list[str]) -> str:
        """Build the sensitivity-master delete Snakefile content.

        Per-member delete rules + analysis-level consolidation rule.
        """
        analysis_dir = str(self.analysis_paths.analysis_dir)
        python_exe = self.python_executable

        rules = []
        per_member_flags = []
        for member_id in member_ids:
            # Snakemake rule names must be valid Python identifiers; sanitize
            # the member_id for the rule name only, keep flag-path interpolation
            # using the original member_id so paths match `_enumerate_expected_*`.
            rule_name_slug = member_id.replace(".", "_").replace("-", "_")
            flag = f"{analysis_dir}/_status/_deleting/member_member-{member_id}.flag"
            per_member_flags.append(flag)
            rules.append(
                f"rule delete_member_{rule_name_slug}:\n"
                f"    output:\n"
                f'        "{flag}"\n'
                f"{self._delete_rule_resources()}"
                f"    shell:\n"
                f'        "{python_exe} -m hhemt.delete_member_runner "\n'
                f'        "--member-id {member_id} "\n'
                f'        "--analysis-dir {analysis_dir}"\n\n'
            )

        consolidation_flag = f"{analysis_dir}/_status/_deleting/analysis_consolidation.flag"
        consolidation_inputs = ",\n        ".join(f'"{f}"' for f in per_member_flags)
        rules.append(
            f"rule delete_analysis_consolidation:\n"
            f"    input:\n"
            f"        {consolidation_inputs if per_member_flags else ''}\n"
            f"    output:\n"
            f'        "{consolidation_flag}"\n'
            f"{self._delete_rule_resources()}"
            f"    shell:\n"
            f'        "{python_exe} -m hhemt.delete_consolidation_runner "\n'
            f'        "--analysis-dir {analysis_dir}"\n\n'
        )

        rule_all = f'rule all:\n    input:\n        "{consolidation_flag}"\n\n'
        return rule_all + "".join(rules)

    def _resolve_delete_mode_from_method(
        self,
        method: Literal["local", "batch_job", "1_job_many_srun_tasks"] | None,
    ) -> Literal["local", "slurm"]:
        """Map ``analysis_config.multi_sim_run_method`` (or None) to delete-executor mode.

        ``None`` or ``"local"`` → ``"local"``; ``"batch_job"`` or
        ``"1_job_many_srun_tasks"`` → ``"slurm"``. Thin delegation to
        ``orchestration.resolve_execution_locus``, which states the rule once; this
        method is KEPT rather than inlined so its callers and its tests bind
        to a stable name. The ``None`` branch covers the
        ``override_multi_sim_run_method`` parameter's "no override" value — NOT an
        unset config field, which Pydantic defaults to ``"local"``.
        """
        return resolve_execution_locus(None, method)

    def _submit_delete_snakemake(
        self,
        snakefile_path: Path,
        *,
        override_multi_sim_run_method: Literal["local", "batch_job", "1_job_many_srun_tasks"] | None = None,
        verbose: bool = True,
        working_subdir: str = ".snakemake_delete",
        logfile_name: str = "snakemake_delete.log",
    ) -> dict:
        """Invoke the delete Snakefile via subprocess.

        Supports both local (``--cores N``) and slurm
        (``--executor slurm --profile <config_dir>``) execution. Mode is
        resolved from ``analysis_config.multi_sim_run_method`` unless an
        explicit ``override_multi_sim_run_method`` is supplied (read-config-
        when-None, the override_ prefix convention).
        """
        analysis_dir = self.analysis_paths.analysis_dir
        snakemake_dir = analysis_dir / working_subdir
        snakemake_dir.mkdir(exist_ok=True)
        logs_dir = self.analysis_paths.analysis_log_directory
        logs_dir.mkdir(parents=True, exist_ok=True)
        logfile = logs_dir / logfile_name

        resolved_method = (
            override_multi_sim_run_method
            if override_multi_sim_run_method is not None
            else self.cfg_analysis.multi_sim_run_method
        )
        executor_mode = self._resolve_delete_mode_from_method(resolved_method)

        cmd_args = self._get_snakemake_base_cmd() + [
            "--snakefile",
            str(snakefile_path),
            "--directory",
            str(snakemake_dir),
            # NOTE: the delete path deliberately RETAINS the `input` rerun-trigger
            # (unlike the run path, narrowed to mtime-only in generate_snakemake_config
            # for post-death-recovery). The DU-sentinel delete rules declare `input:`
            # deps whose SET changes legitimately require the `input` trigger to refire.
            # Do not "consistency"-narrow this to mtime-only.
            "--rerun-triggers",
            "mtime",
            "input",
        ]
        if executor_mode == "slurm":
            config = self.generate_snakemake_config(mode="slurm")
            config_dir = self.write_snakemake_config(config, mode="slurm")
            cmd_args += ["--executor", "slurm", "--profile", str(config_dir)]
        else:
            _max_concurrent = self.cfg_hpc_system.max_concurrent_jobs if self.cfg_hpc_system else None
            cmd_args += ["--cores", str(_max_concurrent or 1)]
        if verbose:
            print(f"[Snakemake] Delete command: {' '.join(cmd_args)}", flush=True)
        with open(logfile, "w") as log_f:
            result = subprocess.run(
                cmd_args,
                cwd=str(analysis_dir),
                stdout=log_f,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        return {
            "success": result.returncode == 0,
            "snakefile_path": snakefile_path,
            "snakemake_logfile": logfile,
            "returncode": result.returncode,
        }

    def submit_delete_workflow(
        self,
        *,
        override_in_flight: bool = False,
        override_multi_sim_run_method: Literal["local", "batch_job", "1_job_many_srun_tasks"] | None = None,
    ) -> dict:
        """Generate and submit the distributed delete Snakefile (non-sensitivity).

        Runs :meth:`_pre_delete_guards` first so the live-sentinel refusal
        fires before any Snakefile is written.
        """
        self._pre_delete_guards(override_in_flight=override_in_flight)

        snakefile_path = self.analysis_paths.analysis_dir / "Snakefile.delete"
        _write_snakefile_atomic(snakefile_path, self._build_delete_snakefile_content())
        return self._submit_delete_snakemake(
            snakefile_path,
            override_multi_sim_run_method=override_multi_sim_run_method,
        )

    def _build_reprocess_delete_snakefile_content(self, *, start_with: str) -> str:
        """Build the SCOPED reprocess-delete Snakefile. Non-sensitivity:
        per-scenario delete_processed_{slug} (processed/-only) when
        start_with=='process' + one delete_reprocess_consolidation (master zarr).
        Sensitivity (per-sub fan-out mirroring the existing
        delete_member_{member} granularity): one delete_member_reprocess_{member}
        per sub (deletes that sub's processed/ across all events when
        start_with=='process' + that sub's analysis_datatree.zarr) + one master
        delete_reprocess_consolidation (sensitivity_datatree.zarr) fanning in on
        the per-sub flags. Flags → _status/_deleting_reprocess/."""
        from hhemt.scenario import compute_event_id_slug

        master_dir = str(self.analysis_paths.analysis_dir)
        python_exe = self.python_executable
        # Snakemake creates `log:` parents, but the shell redirect below runs before
        # that guarantee is reliable under every executor — create the directory here
        # so the `> {log} 2>&1` redirect cannot fail on a missing parent.
        (self.analysis_paths.analysis_dir / "logs" / "delete_reprocess").mkdir(parents=True, exist_ok=True)
        rules: list[str] = []
        leaf_flags: list[str] = []

        def _proc_rule(rule_suffix: str, event_id: str, target_analysis_dir: str, flag: str) -> str:
            # `log:` alone does NOT capture stdout/stderr — Snakemake only declares the
            # path and exempts it from delete-on-failure; the shell must redirect into
            # it. Both halves are required (2026-07-20: 112 delete-runner failures were
            # undiagnosable from the outer snakemake log, which records only "command
            # exited with non-zero exit code"). The SLURM executor's per-job log is NOT
            # a substitute: it lands under the isolated
            # .snakemake_reprocess_delete/.snakemake/slurm_logs/ working subdir and does
            # not exist at all under local --cores execution.
            log = f"{master_dir}/logs/delete_reprocess/delete_processed_{rule_suffix}.log"
            return (
                f"rule delete_processed_{rule_suffix}:\n"
                f'    output:\n        "{flag}"\n'
                f'    log:\n        "{log}"\n'
                f"{self._delete_rule_resources()}"
                f"    shell:\n"
                f'        "{python_exe} -m hhemt.delete_processed_runner "\n'
                f'        "--event-id {event_id} --analysis-dir {target_analysis_dir} "\n'
                f'        "2>&1 | tee {{log}}"\n\n'
            )

        def _zarr_rule(rule_suffix: str, target_analysis_dir: str, flag: str, inputs: list[str]) -> str:
            inp = ",\n        ".join(f'"{f}"' for f in inputs)
            log = f"{master_dir}/logs/delete_reprocess/delete_reprocess_zarr_{rule_suffix}.log"
            return (
                f"rule delete_reprocess_zarr_{rule_suffix}:\n"
                f"    input:\n        {inp if inputs else ''}\n"
                f'    output:\n        "{flag}"\n'
                f'    log:\n        "{log}"\n'
                f"{self._delete_rule_resources()}"
                f"    shell:\n"
                f'        "{python_exe} -m hhemt.delete_reprocess_zarr_runner "\n'
                f'        "--analysis-dir {target_analysis_dir} "\n'
                f'        "2>&1 | tee {{log}}"\n\n'
            )

        def _analysis_rule(rule_suffix: str, member_id: str, sub_dir: str, flag: str, start_with: str) -> str:
            # ONE rule per member (mirrors the existing
            # delete_member_{member} granularity). The runner deletes the sub's
            # processed/ across ALL its events (only when start_with=='process')
            # + the sub's analysis_datatree.zarr.
            proc_arg = " --delete-processed" if start_with == "process" else ""
            log = f"{master_dir}/logs/delete_reprocess/delete_member_reprocess_{rule_suffix}.log"
            return (
                f"rule delete_member_reprocess_{rule_suffix}:\n"
                f'    output:\n        "{flag}"\n'
                f'    log:\n        "{log}"\n'
                f"{self._delete_rule_resources()}"
                f"    shell:\n"
                f'        "{python_exe} -m hhemt.delete_member_reprocess_runner "\n'
                f'        "--member-id {member_id} --analysis-dir {sub_dir}{proc_arg} "\n'
                f'        "2>&1 | tee {{log}}"\n\n'
            )

        is_sensitivity = getattr(self.analysis.cfg_analysis, "toggle_sensitivity_analysis", False)
        if not is_sensitivity:
            if start_with == "process":
                for i in range(len(self.analysis.df_sims)):
                    eid = compute_event_id_slug(self.analysis._retrieve_weather_indexer_using_integer_index(i))
                    slug = eid.replace(".", "_").replace("-", "_")
                    flag = f"{master_dir}/_status/_deleting_reprocess/processed_evt-{eid}.flag"
                    leaf_flags.append(flag)
                    rules.append(_proc_rule(slug, eid, master_dir, flag))
            cons_flag = f"{master_dir}/_status/_deleting_reprocess/reprocess_consolidation.flag"
            rules.append(_zarr_rule("consolidation", master_dir, cons_flag, leaf_flags))
        else:
            # PER-SUB-ANALYSIS fan-out mirroring the EXISTING
            # _build_delete_sensitivity_snakefile_content granularity
            # (delete_member_{member}) — ONE rule per sub, NOT
            # per-(member, event). Each per-sub rule deletes that sub's processed/
            # (across all its events, only when start_with=='process') + that
            # sub's analysis_datatree.zarr via delete_member_reprocess_runner
            # A master rule then deletes sensitivity_datatree.zarr,
            # fanning in on the per-sub flags. Rationale (vs the rejected
            # per-(member,evt) shape): ~n_member jobs instead of ~n_member*n_evt tiny SLURM
            # jobs (avoids scheduler flood on large suites), and reuses the
            # validated per-sub rule granularity rather than a novel shape.
            sub_flags: list[str] = []
            for member_id, sub in self.analysis.sensitivity.members.items():
                sub_dir = str(sub.analysis_paths.analysis_dir)
                member_slug = str(member_id).replace(".", "_").replace("-", "_")
                sub_flag = f"{sub_dir}/_status/_deleting_reprocess/member_reprocess.flag"
                sub_flags.append(sub_flag)
                rules.append(_analysis_rule(member_slug, member_id, sub_dir, sub_flag, start_with))
            # master zarr rule (deletes sensitivity_datatree.zarr); fans in on all per-sub flags.
            master_flag = f"{master_dir}/_status/_deleting_reprocess/reprocess_consolidation.flag"
            rules.append(_zarr_rule("consolidation", master_dir, master_flag, sub_flags))
            cons_flag = master_flag

        rule_all = f'rule all:\n    input:\n        "{cons_flag}"\n\n'
        return rule_all + "".join(rules)

    def submit_reprocess_delete_workflow(
        self,
        *,
        start_with: str,
        override_in_flight: bool = False,
        override_multi_sim_run_method: Literal["local", "batch_job", "1_job_many_srun_tasks"] | None = None,
    ) -> dict:
        """Submit the SCOPED reprocess-delete workflow. Routes the opt-in
        consolidated-zarr (+ processed/ when start_with=='process') deletion
        through the EXISTING delete-executor dispatch so the heavy GPFS deletion
        offloads to SLURM exactly as analysis.delete() does. Runs
        _pre_delete_guards first (parametrized to the scoped namespace). Isolated
        Snakefile.reprocess_delete + .snakemake_reprocess_delete/."""
        self._pre_delete_guards(
            override_in_flight=override_in_flight,
            snakefile_name="Snakefile.reprocess_delete",
            working_subdir=".snakemake_reprocess_delete",
        )
        stale = self.analysis_paths.analysis_dir / "_status" / "_deleting_reprocess"
        if stale.exists():
            # EXEMPT-DU: status-dir-cleanup
            fast_rmtree(stale)
        snakefile = self.analysis_paths.analysis_dir / "Snakefile.reprocess_delete"
        _write_snakefile_atomic(snakefile, self._build_reprocess_delete_snakefile_content(start_with=start_with))
        return self._submit_delete_snakemake(
            snakefile,
            override_multi_sim_run_method=override_multi_sim_run_method,
            working_subdir=".snakemake_reprocess_delete",
            logfile_name="snakemake_reprocess_delete.log",
        )

    def submit_delete_workflow_sensitivity(
        self,
        *,
        member_ids: list[str],
        override_in_flight: bool = False,
        override_multi_sim_run_method: Literal["local", "batch_job", "1_job_many_srun_tasks"] | None = None,
    ) -> dict:
        """Generate and submit the sensitivity-master delete Snakefile.

        Per-member fan-out + analysis-level consolidation.
        """
        self._pre_delete_guards(override_in_flight=override_in_flight)

        snakefile_path = self.analysis_paths.analysis_dir / "Snakefile.delete"
        _write_snakefile_atomic(snakefile_path, self._build_delete_sensitivity_snakefile_content(member_ids))
        return self._submit_delete_snakemake(
            snakefile_path,
            override_multi_sim_run_method=override_multi_sim_run_method,
        )


class SensitivityAnalysisWorkflowBuilder(_ReportingSetDispatchMixin):
    """
    Builder class for generating and executing Snakemake workflows for sensitivity analysis.

    This class handles the unique requirements of sensitivity analysis workflows,
    which involve a hierarchical structure (master analysis → members → simulations)
    with multiple consolidation steps. It composes SnakemakeWorkflowBuilder to reuse
    common workflow patterns while adding sensitivity-specific logic.

    Key Features:
    - Generates flattened master Snakefile with all simulation rules
    - Handles dynamic resource allocation per member
    - Supports multiple consolidation levels (per-member + master)
    - Owns master-Snakefile generation and submission orchestration; delegates only the
      launch mechanics (dry-run validation, tmux / single-job / local / detached-SLURM
      invocation) to the composed SnakemakeWorkflowBuilder

    Parameters
    ----------
    sensitivity_analysis : TRITONSWMM_sensitivity_analysis
        The parent sensitivity analysis object containing configuration and members
    """

    def __init__(self, sensitivity_analysis: "TRITONSWMM_sensitivity_analysis"):
        """
        Initialize the sensitivity analysis workflow builder.

        Parameters
        ----------
        sensitivity_analysis : TRITONSWMM_sensitivity_analysis
            The parent sensitivity analysis object containing configuration and members
        """
        self.sensitivity_analysis = sensitivity_analysis
        self.experiment = sensitivity_analysis.experiment
        self.system = self.experiment._system
        self.analysis_paths = self.experiment.analysis_paths
        self.python_executable = self.experiment._python_executable
        # Unique compile targets (deduplicated by the compile-relevant tuple in
        # sensitivity_analysis._build_unique_system_targets). One Snakemake `rule setup_target_{N}` is emitted per entry
        # so a sensitivity study spanning different gpu_hardware / DEM resolution
        # values gets one setup rule per DISTINCT target rather than one per member.
        # Those rules assert an existing build (native mode); they do not compile.
        self.unique_system_targets = sensitivity_analysis.unique_system_targets

        # Compose base workflow builder for common patterns
        self._base_builder = SnakemakeWorkflowBuilder(self.experiment)
        # The sensitivity-master + reprocess-master process_{model} shells
        # reference self._container_process_prefix; delegate to the base builder's
        # resolved token so all three process-rung sites carry the identical prefix
        # (empty in native mode, so native generated Snakefiles stay byte-identical).
        self._container_process_prefix = self._base_builder._container_process_prefix
        # Same delegation for the in-SIF interpreter token. The `or` fallback is
        # load-bearing: this class's native token is the literal "python" (copied
        # from experiment._python_executable in __init__), NOT the base builder's
        # sys.executable, so falling back to the
        # base builder's resolved attribute would change native emission and
        # break the byte-identity goldens.
        self._process_python_executable = self._base_builder._container_process_python or self.python_executable

    def submit_delete_workflow_sensitivity(
        self,
        *,
        override_in_flight: bool = False,
        override_multi_sim_run_method: Literal["local", "batch_job", "1_job_many_srun_tasks"] | None = None,
    ) -> dict:
        """Submit the distributed sensitivity-master delete workflow.

        Thin facade: derives the ``member_ids`` list from
        ``self.sensitivity_analysis.df_setup.index`` and delegates to
        :meth:`SnakemakeWorkflowBuilder.submit_delete_workflow_sensitivity`
        on the composed base builder. Pre-delete guards (live-sentinel
        refusal, scoped lock-check, comment-recovery) fire inside the base
        builder's method.

        """
        member_ids = self.sensitivity_analysis.df_setup.index.astype(str).tolist()
        return self._base_builder.submit_delete_workflow_sensitivity(
            member_ids=member_ids,
            override_in_flight=override_in_flight,
            override_multi_sim_run_method=override_multi_sim_run_method,
        )

    def _enumerate_member_event_pairs(
        self,
        *,
        context_label: str,
        include_sub=None,
    ) -> tuple[list[str], list[str]]:
        """Best-effort enumeration of the ``(member_id, event_id_slug)`` pairs that
        feed the master generators' per-sim plot-rule wildcards
        (``MEMBER_EVENT_PAIRS_MEMBER`` / ``MEMBER_EVENT_PAIRS_EVT``).

        Shared by ``generate_master_snakefile_content`` and
        ``generate_reprocess_master_snakefile_content`` (one
        tested ``except`` instead of two byte-identical copies). On ANY failure
        it logs a WARNING naming the exception type and returns two EMPTY lists,
        so ``rule all`` does not demand the per-sim panels and the master report
        skips them — the silent-zero becomes a DETECTED-zero. ``include_sub(member_id,
        sub) -> bool`` optionally filters members (the reprocess generator
        gates on completion state); ``None`` includes every member.
        """
        from hhemt.scenario import compute_event_id_slug

        member_event_pairs_member: list[str] = []
        member_event_pairs_evt: list[str] = []
        try:
            # Every member, removed ones included (read-only views): the per-member per-event pages of a removed
            # member read the master tree and the records.
            for member_id, sub in all_members_for_reading_of(self.sensitivity_analysis).items():
                if include_sub is not None and not include_sub(member_id, sub):
                    continue
                for event_iloc in sub.df_sims.index:
                    ev = sub._retrieve_weather_indexer_using_integer_index(event_iloc)
                    member_event_pairs_member.append(str(member_id))
                    member_event_pairs_evt.append(compute_event_id_slug(ev))
        except MemberRemovedError:
            # A gap in a removed member's view must be LOUD at generation. The generic handler below keeps its
            # landed purpose (a member that cannot materialize its event ids), but a view gap caught there turns
            # every member's pages into a warning and a silent zero.
            raise
        except Exception as exc:
            logger.warning(
                "Per-sim panel enumeration failed for the %s (%s: %s). Per-member "
                "per-event plot rules will emit NO wildcarded outputs and the %s "
                "report will skip Per-Simulation panels. This is a silent-zero "
                "unless you are reading this line.",
                context_label,
                type(exc).__name__,
                exc,
                context_label,
            )
            # Best-effort: if any member can't materialize event ids, leave
            # the paired lists empty — per-member per-event plot rules simply emit no
            # wildcarded outputs and the master report skips Per-Simulation panels.
            return [], []
        return member_event_pairs_member, member_event_pairs_evt

    def generate_master_snakefile_content(
        self,
        which: Literal["TRITON", "SWMM", "both"] = "both",
        compression_level: int = 5,
        process_system_level_inputs: bool = False,
        overwrite_system_inputs: bool = False,
        recompile_if_already_done_successfully: bool = False,
        prepare_scenarios: bool = True,
        overwrite_scenario_if_already_set_up: bool = False,
        rerun_swmm_hydro_if_outputs_exist: bool = False,
        process_timeseries: bool = True,
        override_clear_raw: ClearRawValue | None = None,
        pickup_where_leftoff: bool = True,
        debug: bool = False,
        override_report_formats: list[str] | None = None,
        alive_by_token: dict[str, str] | None = None,
        alive_token_to_dir: dict[str, str] | None = None,
    ) -> str:
        """
        For sensitivity analyses.

        Generate flattened master Snakefile with individual simulation rules.

        This method generates a single Snakefile with all simulation rules
        flattened directly into it (no nested Snakemake calls). Each simulation
        gets its own rule with exact resource requirements from its member config.

        This avoids resource contention issues where members with different
        CPU/GPU requirements would fail due to incorrect resource allocation.

        Parameters
        ----------
        which : Literal["TRITON", "SWMM", "both"]
            Which outputs to process
        compression_level : int
            Compression level for output files (0-9)
        process_system_level_inputs : bool
            If True, process system-level inputs in master setup rule
        overwrite_system_inputs : bool
            If True, overwrite existing system input files
        recompile_if_already_done_successfully : bool
            Forwarded to the generated setup rule's ``hhemt.setup_workflow``
            invocation as ``--recompile-if-already-done``, where the flag has no reachable
            consumer: each of that module's three pass-downs to ``TRITONSWMM_system``
            sits behind an ``args.compile_*`` gate that no emitted rule sets.
            The parameter itself is NOT dead —
            ``TRITONSWMM_system.compile_TRITON_SWMM`` / ``compile_TRITON_only`` /
            ``compile_SWMM`` each read it — but only when called directly, never
            through this workflow.
        prepare_scenarios : bool
            If True, prepare scenarios before running
        overwrite_scenario_if_already_set_up : bool
            If True, overwrite existing scenarios
        rerun_swmm_hydro_if_outputs_exist : bool
            If True, rerun SWMM hydrology model even if outputs exist
        process_timeseries : bool
            If True, process timeseries outputs after simulations
        override_clear_raw : ClearRawValue | None
            Runtime override for ``cfg_analysis.clear_raw`` (None reads YAML).
        pickup_where_leftoff : bool
            If True, resume simulations from last checkpoint
        debug : bool
            The run's ``--debug`` flag, emitted as ``--debug`` on every run-simulation rule
            shell when True and on none when False, so the runner can make a coupled clean
            start keep the previous run's snapshot files.

        Returns
        -------
        str
            Master Snakefile content
        """
        from hhemt.scenario import compute_event_id_slug

        # Emit report templates into the master analysis_dir/report/ so the
        # snakemake --report engine can resolve caption= paths.
        _emit_report_artifacts(self.experiment.analysis_paths.analysis_dir)

        # Re-materialize the per-target `_generated/target_*.yaml` files that the
        # setup_target_N rules (emitted below) reference by absolute path. The
        # sensitivity constructor writes them (is_main_orchestrator=True), but
        # `run(from_scratch=True)` fast_rmtree's the analysis_dir AFTER construction;
        # regenerating them here — the single guaranteed post-wipe point every run
        # path reaches — makes the invariant self-enforcing. No-op for the fast-path
        # target (its config lives outside analysis_dir); byte-identical/idempotent on
        # resume (the YAMLs are shell ARGs, not Snakemake input:, so no rerun trigger).
        self.sensitivity_analysis._materialize_target_yamls()

        # Get absolute path to conda environment file using helper
        conda_env_path = self._base_builder._get_conda_env_path()
        master_config_args = self._base_builder._get_config_args(
            analysis_config_yaml=self.experiment.analysis_config_yaml
        )

        # The report cfg is inline on cfg_analysis; source the
        # sensitivity benchmarking independent_vars directly from there so
        # the master Snakefile can wildcard the plot rule per independent_var.
        _report_cfg = _shape_report_cfg(self.experiment)
        _independent_vars: list[str] = (
            list(_report_cfg.sensitivity.independent_vars) if _report_cfg.sensitivity is not None else []
        )
        _group_by_var: str | None = (
            _report_cfg.sensitivity.group_by_var if _report_cfg.sensitivity is not None else None
        )

        # Determine the single enabled model type for sensitivity analysis
        if bool(getattr(self.experiment.cfg_analysis, "process_in_sim_rule", False)):
            raise ConfigurationError(
                field="process_in_sim_rule",
                message=(
                    "process_in_sim_rule=True is not supported on a sensitivity analysis yet: "
                    "the sensitivity-master generator still emits separate process_member_* "
                    "rules, so the toggle would be silently inert. Set it False for this "
                    "analysis, or land the member-rule branch first."
                ),
                config_path=None,
            )
        enabled_models = list(ordered_adapter_keys(self.experiment.cfg_analysis))
        if not enabled_models:
            raise ValueError("No model types enabled in analysis configuration")
        class_table = self.sensitivity_analysis.class_table
        class_table.write(self.experiment.analysis_paths.analysis_dir)

        log_dir_str = str(self.experiment.analysis_paths.analysis_log_directory)
        experiment_id = str(self.experiment.cfg_analysis.analysis_id)
        n_analyses = len(all_members_for_reading_of(self.sensitivity_analysis))
        # Total scenarios across all members. When counting fails the front page omits the
        # count: a member count published as a scenario count would be a different number.
        try:
            total_n_sims = sum(
                len(sub.df_sims) for sub in all_members_for_reading_of(self.sensitivity_analysis).values()
            )
        except Exception as exc:
            logger.warning(
                "Scenario count enumeration failed for the sensitivity master (%s: %s); "
                "the front page omits the scenario count.",
                type(exc).__name__,
                exc,
            )
            total_n_sims = None
        _n_sims_config = f'config["n_sims"] = {total_n_sims}\n' if total_n_sims is not None else ""

        # Compute paired (member_id, event_id) lists for per-member per-event plot rules.
        # Used by `_build_plot_rule_block_per_sim_per_member` and the master `rule all`
        # via `expand(..., zip=True, member_id=MEMBER_EVENT_PAIRS_MEMBER, event_id=MEMBER_EVENT_PAIRS_EVT)`.
        # Event IDs derived via the canonical slug helper used elsewhere in workflow.py.
        member_event_pairs_member, member_event_pairs_evt = self._enumerate_member_event_pairs(
            context_label="sensitivity master"
        )

        # Auto-render — modeled as an explicit Snakemake rule (not an `onsuccess:`
        # hook). `onsuccess:` only fires when rules execute; on a fully up-to-date
        # workflow Snakemake exits with `Nothing to be done` and skips the hook,
        # so the report would never get rendered on resume runs. As a rule with
        # `output: analysis_report.{fmt}` and that output added to `rule all`
        # inputs, Snakemake's DAG planner always considers it: skipped when the
        # report is newer than its plot inputs, fired when stale or missing.
        _render_plan = _render_target_plan(
            override_report_formats, _shape_report_cfg(self.experiment).interactive.report_html_mode
        )

        # Start building the Snakefile
        snakefile_content = f'''# Auto-generated flattened master Snakefile for sensitivity analysis
# Each member simulation phase gets its own rule with appropriate resources

import os
from datetime import datetime as _dt
from hhemt.report_renderers._figure_emission import format_sources_rst as _fmt_sources_rst

try:
    from hhemt.provenance import _describe_version
    _toolkit_version = _describe_version()
except Exception:
    _toolkit_version = "unknown"

# Config dict consumed by report_templates/workflow_description.rst.j2
config["analysis_id"] = {experiment_id!r}
config["toolkit_version"] = _toolkit_version
{_n_sims_config}config["is_sensitivity"] = True
config["n_members"] = {n_analyses}
config["independent_vars"] = {_independent_vars!r}
config["group_by_var"] = {_group_by_var!r}
config["report"] = {{"generated_at": _dt.now().isoformat(timespec="seconds")}}

# Paired (member_id, event_id) lists for per-member per-event plot rules.
# Used by `expand(..., zip=True, member_id=MEMBER_EVENT_PAIRS_MEMBER, event_id=MEMBER_EVENT_PAIRS_EVT)`
# in the master `rule all` and in the per-member per-event plot rule definitions.
MEMBER_EVENT_PAIRS_MEMBER = {member_event_pairs_member!r}
MEMBER_EVENT_PAIRS_EVT = {member_event_pairs_evt!r}

report: "report/workflow_description.rst"

onstart:
    shell("mkdir -p _status {log_dir_str}/sims {log_dir_str}")

# onsuccess: removed — `rule export_scenario_status` (added below) now produces
# scenario_status.csv and workflow_summary.md on the success path via the
# Snakemake DAG.

onerror:
    shell("""
        {self.python_executable} -m hhemt.export_scenario_status \\
            {master_config_args} \\
            > {log_dir_str}/export_scenario_status.log 2>&1
    """)


'''

        # Backend-aware extension resolution. The per-rule emission already uses
        # _output_ext_for via __OUTPUT_EXT__ substitution; rule_all (and the
        # render_report subset derived from it below) MUST match or the DAG
        # planner cannot resolve the wildcards. `_ext` is in scope for every
        # subsequent `rule_all_inputs.append(...)` site below, including those
        # nested inside the `if member_event_pairs_member:` and `if _independent_vars:`
        # blocks (Python's nested-block scoping rules).
        _ext = _resolve_rule_all_extensions(self._base_builder._get_report_cfg_static_backend())

        # Build the rule all with all dependencies
        consolidation_flags = []
        for member_id in self.sensitivity_analysis.members.keys():
            if not class_table.head_keys(member_id):
                continue
            consolidation_flags.append(f"_status/e_consolidate_member-{member_id}_complete.flag")

        # Per-target setup flags. Listed explicitly in rule_all_inputs so
        # the DAG planner can reach setup_target rules even for members whose
        # df_sims is empty (otherwise only reachable via transitive deps through
        # prepare_member rules).
        setup_target_flags = [
            f"_status/a_setup_target_{target.target_id}_complete.flag" for target in self.unique_system_targets
        ]
        # member_id (str) → target_id reverse lookup used when emitting per-member rule
        # dependencies. Built once per Snakefile generation. Keys are coerced to
        # str to match members dict iteration keys regardless of source type.
        member_id_to_target_id: dict[str, int] = {
            str(member_id): target.target_id
            for target in self.unique_system_targets
            for member_id in target.analysis_ids
        }

        rule_all_inputs = [f'"{flag}"' for flag in setup_target_flags]
        rule_all_inputs.extend(f'"{flag}"' for flag in consolidation_flags)
        rule_all_inputs.append(f'"{consolidate_experiment_flag()}"')
        # System-overview at master scope: the DEM and SWMM topology are shared
        # across members, so a single system_overview.png in the master
        # report is the natural place to surface them. Per-analysis summary at
        # master scope renders one row per member. Per-sim plots are wildcarded
        # over every (member_id, event_id) pair so the panels can be compared
        # across members: identical-looking panels are a QC signal, and expected
        # variation is visible too.
        # Per-plot disable — each common-renderer append is gated by
        # renderer_active so a disabled key drops from rule all AND the derived
        # render_report subset (render_rule_input_items below); _disabled resolves
        # to [] for an unconfigured run, preserving byte-identity.
        from hhemt.report_renderers._reporting_sets import master_common_page_targets, renderer_active, set_carries

        _disabled = self._resolve_disabled_renderers(self.experiment)
        for _page_target in master_common_page_targets(_ext, _disabled):
            rule_all_inputs.append(f'"{_page_target}"')
        rule_all_inputs.append('"scenario_status.csv"')
        rule_all_inputs.append('"workflow_summary.md"')

        # ONE resolution of the active set, consumed by BOTH the enumeration below and
        # the dispatcher call later in this method. Two independent resolutions would be
        # two readers of one fact with nothing binding them -- the emission/enumeration
        # parity defect this gate exists to close, one level up.
        _active_set = self._resolve_active_reporting_set(self.experiment)
        rule_all_inputs.extend(
            _per_sim_per_member_rule_all_inputs(
                member_event_pairs_member=member_event_pairs_member,
                disabled=_disabled,
                ext=_ext,
                has_swmm_link_outputs=any(
                    _swmm_family.writes_swmm_outputs(key) for key in self.experiment._get_enabled_model_types()
                ),
                set_carries_renderer=set_carries(_active_set, "per_sim_per_member"),
            )
        )
        if (
            _independent_vars
            and set_carries(_active_set, "sensitivity_benchmarking")
            and renderer_active("sensitivity_benchmarking", _disabled)
        ):
            _e_bench = _ext["sensitivity_benchmarking"]
            # The benchmarking input stem derives from the single-source helper
            # (renderer_kind=benchmarking, descriptor={independent_var}.vs.total).
            _bench_path = _plot_output_template(
                renderer_kind="benchmarking",
                subdir="plots/sensitivity/benchmarking",
                descriptor="{independent_var}.vs.total",
            ).replace("__OUTPUT_EXT__", _e_bench)
            rule_all_inputs.append(f'expand("{_bench_path}", independent_var={_independent_vars!r})')
        # Gate the compute-sensitivity EDA figure on (a) the active set carrying
        # the eda renderer AND (b) eda being configured (enabled_plots non-empty).
        # Inert for the benchmarking/default sets (no eda renderer in the selection),
        # so byte-identity for those sets is preserved.
        _has_eda_artifact = bool(self.experiment.cfg_analysis.eda.enabled_plots)
        # The resolved clear-raw policy (runtime override wins, else the
        # config value). ClearRawValue = Literal["all","none"] | list[...] (config/analysis.py):
        # None is NOT a member, and a LIST form that does not name THIS master's model leaves
        # the raw TRITON binaries the b4b comparison reads intact, so a bare `in ("none",)`
        # test would gate the set off on a legitimate `clear_raw: ["swmm"]` run.
        _resolved_clear_raw = (
            override_clear_raw if override_clear_raw is not None else self.experiment.cfg_analysis.clear_raw
        )
        _has_preserved_raw_outputs = _resolved_clear_raw == "none" or (
            isinstance(_resolved_clear_raw, list) and any(key not in _resolved_clear_raw for key in enabled_models)
        )
        # Enumerate one entry PER registry template, from the same
        # single source the emission site reads, so a four-figure family lists all four
        # here. () for default/benchmarking keeps those sets byte-identical.
        _eda_templates = self._eda_rule_spec_templates()
        # List the EDA figures only when the dispatcher writes their rules: the selection's
        # predicate is the dispatcher's own rule-writing check, evaluated on the same inputs.
        _eda_rule_written = next(
            (
                sel.predicate_key is None
                or self._RENDERER_PREDICATES[sel.predicate_key](
                    {"has_eda_artifact": _has_eda_artifact, "has_preserved_raw_outputs": _has_preserved_raw_outputs}
                )
                for sel in _active_set.renderer_selection
                if sel.builder_key == "eda_compute_sensitivity"
            ),
            False,
        )
        if (
            _eda_templates
            and _has_eda_artifact
            and _eda_rule_written
            and renderer_active("eda_compute_sensitivity", _disabled)
        ):
            _e_eda = _ext["eda_compute_sensitivity"]
            for _eda_tmpl in _eda_templates:
                rule_all_inputs.append(f'"{_eda_tmpl.output_path_template.replace("__OUTPUT_EXT__", _e_eda)}"')
        rule_all_inputs.extend(
            f'"{tmpl.output_path_template.replace("__OUTPUT_EXT__", _ext["model_selection"])}"'
            for tmpl in self._model_selection_templates()
        )
        rule_all_inputs.extend(
            f'"{tmpl.output_path_template.replace("__OUTPUT_EXT__", _ext["dem_processing"])}"'
            for tmpl in self._dem_processing_templates()
        )
        # Snapshot the plot-input list before appending the report targets — the
        # render rule uses this same set as its `input:` so Snakemake's DAG
        # planner re-fires the render whenever any plot output is newer than
        # the existing report.
        render_rule_input_items = [item for item in rule_all_inputs if not item.startswith('"_status/')]
        # Auto-render: every requested format is a top-level target. Snakemake's
        # DAG planning then always considers each report output and skips iff
        # the output is current relative to its plot inputs.
        rule_all_inputs.extend(_render_plan.rule_all_targets)

        snakefile_content += f"""rule all:
    input:
        {", ".join(rule_all_inputs)}

"""

        # Emit one setup rule per unique compile target. For a sensitivity
        # study that varies gpu_hardware or target_dem_resolution across members,
        # this materializes one setup rule per DISTINCT build target rather than one
        # per member. Those rules assert an existing build (native mode) and never
        # compile: no --compile-* flag is emitted below.
        # Backward-compat: a study with no `system_config_yaml` column (or all rows
        # collapsing to one target) yields exactly one rule (`setup_target_0`).
        for target in self.unique_system_targets:
            target_config_args = self._base_builder._get_config_args(
                analysis_config_yaml=self.experiment.analysis_config_yaml,
                system_config_yaml=target.system_config_yaml,
                target_partition=target.target_partition,
            )
            snakefile_content += f'''rule setup_target_{target.target_id}:
    output: "_status/a_setup_target_{target.target_id}_complete.flag"
    log: "{log_dir_str}/setup_target_{target.target_id}.log"
    conda: "{conda_env_path}"
    resources:
{
                self._base_builder._build_resource_block(
                    partition=self.experiment.cfg_analysis.hpc_setup_and_analysis_processing_partition,
                    runtime_min=self.experiment.cfg_analysis.hpc_runtime_min_for_setup,
                    mem_mb=self.experiment.cfg_analysis.hpc_mem_allocation_for_setup_mb,
                    nodes=1,
                    tasks=1,
                    cpus_per_task=1,
                )
            }
    shell:
        """
        mkdir -p {log_dir_str}/sims {log_dir_str} _status
        {self.python_executable} -m hhemt.setup_workflow \\
            {target_config_args} \\
            {"--process-system-inputs " if process_system_level_inputs else ""}\\
            {"--overwrite-system-inputs " if overwrite_system_inputs else ""}\\
            {"--recompile-if-already-done " if recompile_if_already_done_successfully else ""}\\
            --flag-output {{output}} \\
            --rule-name setup_target_{target.target_id} \\
            --target-id {target.target_id} \\
            2>&1 | tee {{log}}
        """

'''

        # Write per-member_id input fingerprint files (compare-and-write).
        # Per-member_id input fingerprint files declared as `input:` of every
        # member rule. When a row in the parent sensitivity CSV/Excel
        # changes (any independent_vars column value), the corresponding
        # fingerprint file's content changes → its mtime bumps → Snakemake's
        # mtime trigger re-runs only that member_id's rule chain.
        status_dir = self.experiment.analysis_paths.analysis_dir / "_status"
        status_dir.mkdir(parents=True, exist_ok=True)
        for member_id, analysis in self.sensitivity_analysis.members.items():
            fingerprint_path = status_dir / f"member-{member_id}_inputs.json"
            self.sensitivity_analysis._write_member_id_fingerprint(analysis, fingerprint_path)
        if len(self.sensitivity_analysis.independent_vars) == 0:
            print(
                "[Sensitivity] WARNING: independent_vars is empty; sensitivity-row-edit rerun trigger is a no-op",
                flush=True,
            )

        # Generate simulation rules for each member
        analysis_flags = []
        for member_id, analysis in self.sensitivity_analysis.members.items():
            if not class_table.head_keys(member_id):
                continue
            # Extract resource requirements from member config
            n_mpi = analysis.cfg_analysis.n_mpi_procs or 1
            n_omp = analysis.cfg_analysis.n_omp_threads or 1
            n_gpus = analysis.cfg_analysis.n_gpus or 0
            n_nodes = analysis.cfg_analysis.n_nodes or 1
            hpc_time = analysis.cfg_analysis.hpc_time_min_per_sim or 30
            mem_per_cpu = analysis.cfg_analysis.mem_gb_per_cpu or 2
            gpus_per_node_config = (
                resolve_gpus_per_node(analysis.cfg_hpc_system, analysis.cfg_analysis.hpc_ensemble_partition) or 0
            )
            cpus_per_sim = n_mpi * n_omp
            run_mode = analysis.cfg_analysis.run_mode

            sub_config_args = self._base_builder._get_config_args(
                analysis_config_yaml=analysis.analysis_config_yaml,
                system_config_yaml=analysis._system.system_config_yaml,
            )
            # The run_simulation_runner resolves + injects the GPU
            # hardware from --target-partition. Pass the per-sub ensemble partition
            # so the sim runs (and any per-sim GPU compile) target the right hardware.
            sub_gpu_compile_config_args = self._base_builder._get_config_args(
                analysis_config_yaml=analysis.analysis_config_yaml,
                system_config_yaml=analysis._system.system_config_yaml,
                target_partition=analysis.cfg_analysis.hpc_ensemble_partition,
            )

            # gpu_alloc_mode comes from the shared hpc_system_config (one value for
            # the whole master), while gpu_hw below is resolved per member from that
            # member's ensemble partition.
            gpu_alloc_mode = self._base_builder._resolve_gpu_alloc_mode()

            # Setup-target flag this member depends on. Keyed by
            # str(member_id) to match the map built before the rule_all section.
            setup_target_flag = f"_status/a_setup_target_{member_id_to_target_id[str(member_id)]}_complete.flag"

            # Build resource blocks for this member
            prep_resources_member = self._base_builder._build_resource_block(
                partition=analysis.cfg_analysis.hpc_setup_and_analysis_processing_partition,
                runtime_min=analysis.cfg_analysis.prepare_runtime_min,
                mem_mb=mem_per_cpu * 1000,
                nodes=1,
                tasks=1,
                cpus_per_task=1,
            )

            # The SLURM executor maps the `tasks` resource to --ntasks (non-GPU) or
            # --ntasks-per-gpu (gres-GPU), and `threads` to --cpus-per-task only. `threads`
            # never governs --ntasks. Verified against snakemake-executor-plugin-slurm
            # v2.0.3 submit_string.py:79-128. snakemake_threads drives the Snakemake
            # scheduler's local concurrency accounting and the --cpus-per-task fallback.
            snakemake_threads = cpus_per_sim

            # gpu_hardware resolves from the HPC-system config -- the ensemble
            # partition's PartitionSpec, via resolve_gpu_target -- never from
            # cfg_system: gpu_hardware is retired from system_config, whose loader
            # pops it with a warning, so a `system.gpu_hardware` column reaches nothing.
            gpu_hw = resolve_gpu_target(analysis.cfg_hpc_system, analysis.cfg_analysis.hpc_ensemble_partition)[0]
            sim_resources_member = self._base_builder._build_resource_block(
                partition=analysis.cfg_analysis.hpc_ensemble_partition,
                runtime_min=hpc_time,
                mem_mb=int(mem_per_cpu * n_mpi * n_omp * 1000),
                nodes=n_nodes,
                tasks=n_mpi,
                cpus_per_task=n_omp,
                gpus_total=n_gpus,
                gpus_per_node_config=gpus_per_node_config,
                gpu_hardware=gpu_hw,
                gpu_alloc_mode=gpu_alloc_mode,
                mpi=(run_mode in ["hybrid", "mpi"]),
            )

            process_resources_member = self._base_builder._build_resource_block(
                partition=analysis.cfg_analysis.hpc_setup_and_analysis_processing_partition,
                runtime_min=analysis.cfg_analysis.hpc_runtime_min_for_sim_output_processing,
                mem_mb=analysis.cfg_analysis.hpc_mem_allocation_for_sim_output_processing_mb,
                nodes=1,
                tasks=1,
                cpus_per_task=2,
            )

            # For each simulation in this member
            analysis_sim_flags = []
            scheduled_events: list[tuple[str, int, list[str]]] = []
            for event_iloc in analysis.df_sims.index:
                event_id = compute_event_id_slug(analysis._retrieve_weather_indexer_using_integer_index(event_iloc))
                # Rule names must be valid Python identifiers (no `.`, `-`).
                # Flag paths keep the hyphen-delimited format for wildcard parsing.
                member_id_rule = str(member_id).replace(".", "_").replace("-", "_")
                event_id_rule = event_id.replace(".", "_").replace("-", "_")
                event_final_flags: list[str] = []
                # Step 1: Scenario preparation (if enabled)
                if prepare_scenarios:
                    prep_rule_name = f"prepare_member_{member_id_rule}_evt_{event_id_rule}"
                    prep_outflag = f"_status/b_prepare_member-{member_id}_evt-{event_id}_complete.flag"

                    snakefile_content += f'''rule {prep_rule_name}:
    input:
        "{setup_target_flag}",
        "_status/member-{member_id}_inputs.json"
    output: "{prep_outflag}"
    priority: 10
    log: "{log_dir_str}/sims/{prep_rule_name}.log"
    conda: "{conda_env_path}"
    resources:
{prep_resources_member}
    shell:
        """
        mkdir -p {log_dir_str}/sims {log_dir_str} _status
        {self.python_executable} -m hhemt.prepare_scenario_runner \\
            --event-iloc {event_iloc} \\
            {sub_config_args} \\
            {"--overwrite-scenario-if-already-set-up " if overwrite_scenario_if_already_set_up else ""}\\
            {"--rerun-swmm-hydro " if rerun_swmm_hydro_if_outputs_exist else ""}\\
            --flag-output {{output}} \\
            --rule-name {prep_rule_name} \\
            --member-id {member_id} \\
            --event-id {event_id} \\
            2>&1 | tee {{log}}
        """

'''

                # Each head/key gets its own rule and sentinel; shared/skipped pairs
                # have no run or process rule and are resolved through the class table.
                for model_type in class_table.head_keys(member_id):
                    sim_rule_name = f"simulation_{model_type}_member_{member_id_rule}_evt_{event_id_rule}"
                    sim_outflag = f"_status/c_run_{model_type}_member-{member_id}_evt-{event_id}_complete.flag"
                    upstream_flag = prep_outflag if prepare_scenarios else setup_target_flag
                    _sentinel_token = f"simulation_{model_type}_member_{member_id}_evt-{event_id}"
                    if _sentinel_token in (alive_by_token or {}):
                        snakefile_content += self._base_builder._emit_wait_for_sim_rule_block(
                            rule_token=_sentinel_token,
                            flag_output_path=sim_outflag,
                            run_rule_inputs=[upstream_flag, f"_status/member-{member_id}_inputs.json"],
                            wait_walltime_cap_min=analysis.cfg_analysis.hpc_max_wait_for_inflight_min,
                            analysis_dir_override=(alive_token_to_dir or {}).get(
                                _sentinel_token, str(analysis.analysis_paths.analysis_dir)
                            ),
                        )
                    else:
                        _sim_threads = snakemake_threads
                        _sim_resources = sim_resources_member
                        _hecras_threads = _hecras_solve_threads(analysis.cfg_analysis, model_type)
                        if _hecras_threads is not None:
                            _sim_threads = _hecras_threads
                            _sim_resources = self._base_builder._build_resource_block(
                                partition=self._base_builder._cpu_sim_partition(analysis.cfg_analysis),
                                runtime_min=hpc_time,
                                mem_mb=max(int(mem_per_cpu * _hecras_threads * 1000), HECRAS_MIN_SIM_MEM_MB),
                                nodes=1,
                                tasks=1,
                                cpus_per_task=_hecras_threads,
                                gpus_total=0,
                                gpus_per_node_config=0,
                            )
                        _loc = self._base_builder._resolved_execution_locus
                        snakefile_content += f'''rule {sim_rule_name}:
    input:
        "{upstream_flag}",
        "_status/member-{member_id}_inputs.json"
    output: "{sim_outflag}"
    retries: {self._base_builder._resolved_simulate_retries()}
    priority: {20 if registry.descriptor(model_type).launch_capabilities.serial_only else 0}
    log: "{log_dir_str}/sims/{sim_rule_name}.log"
    conda: "{conda_env_path}"
    threads: {_sim_threads}
    resources:
{_sim_resources}
    shell:
        """
        mkdir -p {log_dir_str}/sims {log_dir_str} _status
        {self.python_executable} -m hhemt.run_simulation_runner \\
            --event-iloc {event_iloc} \\
            {sub_gpu_compile_config_args} \\
            --model-type {model_type} \\
            --member-id {member_id} \\
            {"--pickup-where-leftoff " if pickup_where_leftoff else ""}{"--debug " if debug else ""}\\
            --flag-output {{output}} \\
            --rule-name {sim_rule_name} {"--execution-locus " + _loc + " " if _loc else ""}\\
            --event-id {event_id} \\
            2>&1 | tee {{log}}
        """

'''
                    if process_timeseries:
                        process_rule_name = f"process_{model_type}_member_{member_id_rule}_evt_{event_id_rule}"
                        process_outflag = (
                            f"_status/d_process_{model_type}_member-{member_id}_evt-{event_id}_complete.flag"
                        )
                        # The analysis-wide scope "both" means "every model's own scope": a drainage-only model's
                        # process step must not require a TRITON-writing model to have completed (a dependency
                        # this rule's inputs do not state). An explicit TRITON or SWMM scope still applies as given.
                        process_which = _process_which_for(model_type) if which == "both" else which
                        snakefile_content += f'''rule {process_rule_name}:
    input:
        "{sim_outflag}",
        "_status/member-{member_id}_inputs.json"
    output: "{process_outflag}"
    log: "{log_dir_str}/sims/{process_rule_name}.log"
    conda: "{conda_env_path}"
    resources:
{process_resources_member}
    shell:
        """
        mkdir -p {log_dir_str}/sims {log_dir_str} _status
        {self._container_process_prefix}{self._process_python_executable} -m hhemt.process_timeseries_runner \\
            --event-iloc {event_iloc} \\
            {sub_config_args} \\
            --model-type {model_type} \\
            --which {process_which} \\
            {f"--override-clear-raw '{json.dumps(override_clear_raw)}' " if override_clear_raw is not None else ""}\\
            --compression-level {compression_level} \\
            --flag-output {{output}} \\
            --rule-name {process_rule_name} \\
            --member-id {member_id} \\
            --event-id {event_id} \\
            2>&1 | tee {{log}}
        """

'''
                        final_flag = process_outflag
                    else:
                        final_flag = sim_outflag
                    analysis_sim_flags.append(final_flag)
                    event_final_flags.append(final_flag)
                scheduled_events.append((event_id, int(event_iloc), event_final_flags))

            analysis_flag = f"_status/e_consolidate_member-{member_id}_complete.flag"
            analysis_flags.append(analysis_flag)

            # Consolidate outputs after all sims have been run. Sanitize for
            # use as a Snakemake rule identifier.
            prefix = self.sensitivity_analysis.member_prefix
            consolidate_inputs = [f'"{flag}"' for flag in analysis_sim_flags]
            consolidate_inputs.append(f'"_status/member-{member_id}_inputs.json"')
            # DR-20: a member configured for the write-through gets its allocation and per-event write rules, and its
            # consolidate rule waits for every write-through flag, so its serial step finds every event final.
            member_write_rules, member_write_flags = self._base_builder._build_member_write_through_rules(
                member_id=member_id,
                member_id_rule=member_id_rule,
                analysis=analysis,
                sub_config_args=sub_config_args,
                scheduled=scheduled_events if process_timeseries else [],
                log_dir_str=log_dir_str,
                conda_env_path=conda_env_path,
                compression_level=compression_level,
            )
            snakefile_content += member_write_rules
            consolidate_inputs.extend(f'"{flag}"' for flag in member_write_flags)
            snakefile_content += f'''rule consolidate_{prefix}{member_id_rule}:
    input: {", ".join(consolidate_inputs)}
    output: "{analysis_flag}"
    log: "{log_dir_str}/sims/consolidate_{prefix}{member_id}.log"
    conda: "{conda_env_path}"
    resources:
{
                self._base_builder._build_resource_block(
                    partition=analysis.cfg_analysis.hpc_setup_and_analysis_processing_partition,
                    runtime_min=analysis.cfg_analysis.hpc_runtime_min_for_analysis_output_consolidation,
                    mem_mb=analysis.cfg_analysis.hpc_mem_allocation_for_sim_output_processing_mb,
                    nodes=1,
                    tasks=1,
                    cpus_per_task=1,
                )
            }
    shell:
        """
        mkdir -p {log_dir_str}/sims {log_dir_str} _status
        {self.python_executable} -m hhemt.consolidate_workflow \\
            {sub_config_args} \\
            --which {which} \\
            --compression-level {compression_level} \\
            --flag-output {{output}} \\
            --rule-name consolidate_{prefix}{member_id_rule} \\
            --member-id {member_id} \\
            2>&1 | tee {{log}}
        """

'''

        # Generate experiment consolidation rule. The flag name comes from the CENTRAL
        # builder, never a literal: this site hardcoded it while the reprocess site
        # already used the builder, so a builder-only edit produced a production
        # Snakefile naming the OLD flag and a reprocess Snakefile naming the NEW one.

        # The consolidation resources come from the last ACTIVE member's config (the value the leaked loop variable
        # held), else the experiment's own: a master whose every member was removed has no active member, and the
        # loop variable is then unbound.
        _active_members = list(self.sensitivity_analysis.members.values())
        _consolidation_cfg = _active_members[-1].cfg_analysis if _active_members else self.experiment.cfg_analysis
        snakefile_content += f'''rule experiment_consolidation:
    input: {", ".join([f'"{flag}"' for flag in analysis_flags])}
    output: "{consolidate_experiment_flag()}"
    log: "{log_dir_str}/experiment_consolidation.log"
    conda: "{conda_env_path}"
    resources:
{
            self._base_builder._build_resource_block(
                partition=self.experiment.cfg_analysis.hpc_setup_and_analysis_processing_partition,
                runtime_min=_consolidation_cfg.hpc_runtime_min_for_analysis_output_consolidation,
                mem_mb=_consolidation_cfg.hpc_mem_allocation_for_analysis_output_consolidation_mb,
                nodes=1,
                tasks=1,
                cpus_per_task=1,
            )
        }
    shell:
        """
        mkdir -p {log_dir_str}/sims {log_dir_str} _status
        {self.python_executable} -m hhemt.consolidate_workflow \\
            {master_config_args} \\
            --consolidate-sensitivity-analysis-outputs \\
            --which {which} \\
            --compression-level {compression_level} \\
            --flag-output {{output}} \\
            --rule-name experiment_consolidation \\
            2>&1 | tee {{log}}
        """
'''

        # Registry-driven plot-rule dispatch at master scope. The
        # benchmarking set drives the seven unconditional renderers + the two conditional
        # sensitivity renderers (per_sim_per_member, sensitivity_benchmarking), gated
        # by predicate_key against the method-local member_event_pairs_member /
        # _independent_vars threaded in via predicate_inputs. The export rule is a
        # set-invariant non-figure rule (NOT a renderer_selection
        # entry); the interleave hook flushes it BETWEEN the unconditional and
        # conditional renderers, byte-matching the pre-refactor emission order.
        # Master uses f_consolidate_experiment_complete.flag (NOT the multisim
        # e_consolidate_complete flag).
        snakefile_content += self._emit_active_set_plot_rules(
            _active_set,
            input_flag=consolidate_experiment_flag(),
            predicate_inputs={
                "independent_vars": _independent_vars,
                "member_event_pairs_member": member_event_pairs_member,
                "has_eda_artifact": _has_eda_artifact,
                "has_preserved_raw_outputs": _has_preserved_raw_outputs,
                "has_swmm_link_outputs": any(
                    _swmm_family.writes_swmm_outputs(key) for key in self.experiment._get_enabled_model_types()
                ),
            },
            disabled=_disabled,
            interleave_after_unconditional=lambda: self._base_builder._build_export_scenario_status_rule(
                input_flag=consolidate_experiment_flag(),
            ),
        )

        # Render-report rule (replaces the broken onsuccess auto-render approach).
        # Single rule wildcarded on `format` — Snakemake fires it once per
        # `analysis_report.{fmt}` target listed in `rule all`.
        render_inputs_str = ",\n        ".join(render_rule_input_items)
        snakefile_content += f'''
rule render_report:
    input:
        {render_inputs_str}
{_render_plan.rule_head(log_dir_str)}
    resources:
{
            self._base_builder._build_resource_block(
                partition=self.experiment.cfg_analysis.hpc_setup_and_analysis_processing_partition,
                runtime_min=30,
                mem_mb=self.experiment.cfg_analysis.mem_gb_per_cpu * 1000,
                nodes=1,
                tasks=1,
                cpus_per_task=1,
            )
        }
    shell:
        """
        {self.python_executable} -m hhemt.render_report_runner \\
            {master_config_args}{self._base_builder._report_config_args()} \\
{_render_plan.format_shell_line}            2>&1 | tee {{log}}
        """
'''

        return snakefile_content

    def generate_reprocess_master_snakefile_content(
        self,
        which: Literal["TRITON", "SWMM", "both"] = "both",
        compression_level: int = 5,
        override_report_formats: list[str] | None = None,
        start_with: Literal["process", "consolidate", "render"] = "consolidate",
    ) -> str:
        """Generate a reprocess-scoped master Snakefile for the sensitivity master.

        Sibling to :meth:`generate_master_snakefile_content` — keeps the full
        master generator stable while emitting only the downstream rules needed
        for a master-level reprocess:

        - ``rule consolidate_{prefix}{member_id}`` for each member WITH AT
          LEAST ONE COMPLETED SIM (filtered by ``c_run_*`` flag existence on
          disk). members with zero completed sims are silently excluded
          from the DAG — no per-member consolidate rule emitted, no fingerprint
          fallback input. Per-member resources are sourced from the
          member's own ``cfg_analysis`` (honoring per-row overrides for
          ``hpc_mem_allocation_for_sim_output_processing_mb`` and partition).
        - Under ``start_with='process'``: for each (member_id, event_id) whose
          ``c_run_*`` flag exists AND whose ``d_process_*`` flag does NOT
          exist on disk, emit a per-member per-event ``rule process_{model_type}_member_{member_id}_evt_{event_id}``
          mirroring the canonical sensitivity workflow generator's process
          emit in generate_master_snakefile_content. The per-member consolidate's input list
          dynamically mixes ``d_process_*`` flags (newly-emitted process rules)
          and ``c_run_*`` flags (events already processed). The per-member
          consolidate shell appends ``--allow-incomplete`` ONLY when at least
          one event in this member went through the conditional process
          emit (truly mixed state); fully-complete members retain the
          consolidate runner's existing fail-fast behavior. Under
          ``start_with='consolidate'`` or ``'render'``: no process rules
          emitted; consolidate consumes ``c_run_*`` flags directly and
          ``--allow-incomplete`` is not added (fail-fast preserved).
        - ``rule experiment_consolidation`` aggregating the per-member flags into
          ``f_consolidate_experiment_complete.flag`` (overwrite + allow-incomplete
          baked).
        - The full plot + ``export_scenario_status`` + ``render_report`` rules,
          reusing the same helpers as the production master Snakefile so the
          rendered report is identical.

        The reprocess driver invokes this Snakefile via
        ``submit_reprocess_workflow``-equivalent dispatch in
        :meth:`TRITONSWMM_sensitivity_analysis.reprocess` against the same
        ``analysis_dir/.snakemake/`` directory as the full master Snakefile. The
        distinct ``Snakefile.reprocess`` path is not what keeps the two apart:
        the reprocess submission passes ``--nolock``, and the
        ``_status/_orchestrator/`` liveness gate refuses fast when a live
        orchestration driver for this master analysis exists (see
        ``submit_reprocess_workflow``).

        Parameters
        ----------
        which
            ``"both"`` / ``"TRITON"`` / ``"SWMM"`` — threaded into the
            consolidate rule shells' ``--which`` flag.
        compression_level
            Compression level (0-9) for the consolidate rule shells.
        override_report_formats
            List of report formats to render. ``None`` (default) reads
            ``report.interactive.report_html_mode``; a list overrides it.
        start_with
            Stage to re-fire from. ``"process"`` enables conditional per-member
            per-event process_timeseries emission (only emit for
            (member_id, event_id) pairs whose d_process flag is missing).
            ``"consolidate"`` and ``"render"`` skip process emission entirely
            and the per-member consolidate consumes c_run flags directly.
        """
        from hhemt.scenario import compute_event_id_slug

        # Emit report templates into master analysis_dir/report/ so the
        # snakemake --report engine can resolve caption= paths. Mirrors the
        # full master generator.
        _emit_report_artifacts(self.experiment.analysis_paths.analysis_dir)

        conda_env_path = self._base_builder._get_conda_env_path()
        master_config_args = self._base_builder._get_config_args(
            analysis_config_yaml=self.experiment.analysis_config_yaml
        )

        # Sensitivity benchmarking + per-sim plotting context (sourced same as
        # the full master generator so render targets match).
        _report_cfg = _shape_report_cfg(self.experiment)
        _independent_vars: list[str] = (
            list(_report_cfg.sensitivity.independent_vars) if _report_cfg.sensitivity is not None else []
        )
        _group_by_var: str | None = (
            _report_cfg.sensitivity.group_by_var if _report_cfg.sensitivity is not None else None
        )

        enabled_models = list(ordered_adapter_keys(self.experiment.cfg_analysis))
        if not enabled_models:
            raise ValueError("No model types enabled in analysis configuration")
        class_table = self.sensitivity_analysis.class_table

        log_dir_str = str(self.experiment.analysis_paths.analysis_log_directory)
        experiment_id = str(self.experiment.cfg_analysis.analysis_id)
        n_analyses = len(all_members_for_reading_of(self.sensitivity_analysis))
        try:
            total_n_sims = sum(
                len(sub.df_sims) for sub in all_members_for_reading_of(self.sensitivity_analysis).values()
            )
        except Exception as exc:
            logger.warning(
                "Scenario count enumeration failed for the reprocess master (%s: %s); "
                "the front page omits the scenario count.",
                type(exc).__name__,
                exc,
            )
            total_n_sims = None
        _n_sims_config = f'config["n_sims"] = {total_n_sims}\n' if total_n_sims is not None else ""

        # Paired (member_id, event_id) lists for per-member per-event plot rules.
        # Report-target invariant: only include a sub's (member_id, event_id) pairs
        # when the sub passes the shared summary-existence predicate (matches
        # consolidate_sensitivity_datatree's whole-sub skip). The
        # c_run_* flag is a STRICTLY WEAKER signal — a sim can have
        # run with its summary absent — so enumerating a per-sim plot/report
        # target on c_run produces an unsatisfiable target the renderer fails on.
        from hhemt.constants import sim_run_flag_per_member

        analysis_dir_for_pairs = self.experiment.analysis_paths.analysis_dir

        def _sub_included_for_reprocess(member_id, sub) -> bool:
            """Shared sub-inclusion predicate for MEMBER_EVENT_PAIRS, completed_member_ids,
            and the per-member consolidate-emission loop, so the
            ``analysis_flags != _expected_analysis_flags`` check below holds. On the
            consolidate/render paths a sub is included
            iff ALL its summaries exist (matches consolidate_sensitivity_datatree's
            whole-sub skip -> no per-member consolidate FileNotFoundError:
            the per-member consolidate is a pure summary CONSUMER via
            consolidate_to_datatree/_retrieve_combined_output, which has no
            per-sub allow_incomplete). On the process path a sub with >=1
            completed sim (c_run) is ALSO included so its self-healed divergent
            events get a process rebuild rule: the stale-flag self-heal
            (_reconcile_stale_process_flags_against_summaries) unlinked the stale
            d_process flag at reprocess entry (c_run present, summary absent); the
            per-EVENT c_run filter in the per-member loop admits those events; the
            process-emit gate re-emits their rebuild rule; the per-member consolidate
            then runs with --allow-incomplete via the existing
            had_conditional_process_emit mixed-state path. The start_with
            disjunct is INERT on the default consolidate/render paths (which have
            no self-heal — it is guarded on start_with == 'process')."""
            if getattr(sub, "is_recorded_member", False):
                # A removed member's summaries are in the master tree: reportable on the consolidate and render
                # paths, refused on the process path (its raw output no longer exists).
                return start_with != "process"
            member_models = class_table.head_keys(member_id)
            if not member_models:
                return False
            if _analysis_summaries_complete(sub, member_models):
                return True
            if start_with == "process":
                for _evt_iloc in sub.df_sims.index:
                    _evt = compute_event_id_slug(sub._retrieve_weather_indexer_using_integer_index(_evt_iloc))
                    if any(
                        (analysis_dir_for_pairs / sim_run_flag_per_member(key, str(member_id), _evt)).exists()
                        for key in member_models
                    ):
                        return True
            return False

        member_event_pairs_member, member_event_pairs_evt = self._enumerate_member_event_pairs(
            context_label="reprocess master",
            include_sub=_sub_included_for_reprocess,
        )

        _render_plan = _render_target_plan(
            override_report_formats, _shape_report_cfg(self.experiment).interactive.report_html_mode
        )

        # Snakefile preamble — config dict + onstart/onerror hooks identical to
        # the production master generator so the rendered report's metadata
        # surface is unchanged on reprocess.
        snakefile_content = f'''# Auto-generated reprocess-scoped master Snakefile for sensitivity analysis
# Re-runs downstream stages (per-member consolidate + master consolidation +
# plots + render) against existing per-member sim completion flags. No
# simulation or scenario-preparation rules are emitted.

import os
from datetime import datetime as _dt
from hhemt.report_renderers._figure_emission import format_sources_rst as _fmt_sources_rst

try:
    from hhemt.provenance import _describe_version
    _toolkit_version = _describe_version()
except Exception:
    _toolkit_version = "unknown"

config["analysis_id"] = {experiment_id!r}
config["toolkit_version"] = _toolkit_version
{_n_sims_config}config["is_sensitivity"] = True
config["n_members"] = {n_analyses}
config["independent_vars"] = {_independent_vars!r}
config["group_by_var"] = {_group_by_var!r}
config["report"] = {{"generated_at": _dt.now().isoformat(timespec="seconds")}}

MEMBER_EVENT_PAIRS_MEMBER = {member_event_pairs_member!r}
MEMBER_EVENT_PAIRS_EVT = {member_event_pairs_evt!r}

report: "report/workflow_description.rst"

onstart:
    shell("mkdir -p _status {log_dir_str}/sims {log_dir_str}")

onerror:
    shell("""
        {self.python_executable} -m hhemt.export_scenario_status \\
            {master_config_args} \\
            > {log_dir_str}/export_scenario_status.log 2>&1
    """)


'''

        _ext = _resolve_rule_all_extensions(self._base_builder._get_report_cfg_static_backend())

        # rule all — mirrors the production master generator's render-target
        # set (system_overview, per_analysis_summary, scenario_status_appendix,
        # errors_and_warnings, scenario_status.csv, workflow_summary.md, per-member
        # per-event plots, sensitivity-benchmarking plots, analysis_report.*).
        # Determine the set of members that will actually emit per-member
        # consolidate rules — invariant: only members with at
        # least one c_run_* flag on disk get a per-member consolidate rule (the
        # per-member loop further down enforces this with the same predicate).
        # rule_all's consolidation_flags list initializes from THIS filtered
        # set, not the full sensitivity-definition set. Snakemake's DAG
        # planner would otherwise complain about missing inputs for the
        # consolidate rules we never emit for un-completed members.
        from hhemt.constants import (
            consolidate_analysis_flag,
        )

        completed_member_ids: list[str] = []
        for member_id_check, sub_check in self.sensitivity_analysis.members.items():
            # Shared start_with-aware sub-inclusion predicate (lockstep with
            # MEMBER_EVENT_PAIRS and the per-member loop) — keeps the
            # analysis_flags == _expected_analysis_flags check true. Summary-existence on consolidate/render;
            # + rebuildable-on-process. Replaces the prior per-event c_run scan.
            if _sub_included_for_reprocess(member_id_check, sub_check):
                completed_member_ids.append(str(member_id_check))
        consolidation_flags = [consolidate_analysis_flag(member_id) for member_id in completed_member_ids]
        rule_all_inputs = [f'"{flag}"' for flag in consolidation_flags]
        rule_all_inputs.append(f'"{consolidate_experiment_flag()}"')
        # Per-plot disable — mirrors the production-master rule_all_inputs
        # site: each common-renderer append gated by renderer_active so a disabled
        # key drops from rule all AND the derived render_report subset; _disabled
        # resolves to [] for an unconfigured run, preserving byte-identity.
        from hhemt.report_renderers._reporting_sets import master_common_page_targets, renderer_active, set_carries

        _disabled = self._resolve_disabled_renderers(self.experiment)
        for _page_target in master_common_page_targets(_ext, _disabled):
            rule_all_inputs.append(f'"{_page_target}"')
        rule_all_inputs.append('"scenario_status.csv"')
        rule_all_inputs.append('"workflow_summary.md"')
        # ONE resolution of the active set, consumed by BOTH the enumeration below and
        # the dispatcher call later in this method -- see the master generator's twin.
        _active_set = self._resolve_active_reporting_set(self.experiment)
        rule_all_inputs.extend(
            _per_sim_per_member_rule_all_inputs(
                member_event_pairs_member=member_event_pairs_member,
                disabled=_disabled,
                ext=_ext,
                has_swmm_link_outputs=any(
                    _swmm_family.writes_swmm_outputs(key) for key in self.experiment._get_enabled_model_types()
                ),
                set_carries_renderer=set_carries(_active_set, "per_sim_per_member"),
            )
        )
        if (
            _independent_vars
            and set_carries(_active_set, "sensitivity_benchmarking")
            and renderer_active("sensitivity_benchmarking", _disabled)
        ):
            _e_bench = _ext["sensitivity_benchmarking"]
            # The benchmarking input stem derives from the single-source helper
            # (renderer_kind=benchmarking, descriptor={independent_var}.vs.total).
            _bench_path = _plot_output_template(
                renderer_kind="benchmarking",
                subdir="plots/sensitivity/benchmarking",
                descriptor="{independent_var}.vs.total",
            ).replace("__OUTPUT_EXT__", _e_bench)
            rule_all_inputs.append(f'expand("{_bench_path}", independent_var={_independent_vars!r})')
        # Gate the compute-sensitivity EDA figure on (a) the active set carrying
        # the eda renderer AND (b) eda being configured (enabled_plots non-empty).
        # Inert for the benchmarking/default sets (no eda renderer in the selection),
        # so byte-identity for those sets is preserved.
        _has_eda_artifact = bool(self.experiment.cfg_analysis.eda.enabled_plots)
        # The reprocess generator runs no sims and takes no clear-raw runtime
        # override (override_clear_raw is NOT in this method's scope), so the resolved policy
        # is the config value alone. Same list-aware test as the master generator.
        _resolved_clear_raw = self.experiment.cfg_analysis.clear_raw
        _has_preserved_raw_outputs = _resolved_clear_raw == "none" or (
            isinstance(_resolved_clear_raw, list) and any(key not in _resolved_clear_raw for key in enabled_models)
        )
        # Enumerate one entry PER registry template, from the same
        # single source the emission site reads, so a four-figure family lists all four
        # here. () for default/benchmarking keeps those sets byte-identical.
        _eda_templates = self._eda_rule_spec_templates()
        # List the EDA figures only when the dispatcher writes their rules: the selection's
        # predicate is the dispatcher's own rule-writing check, evaluated on the same inputs.
        _eda_rule_written = next(
            (
                sel.predicate_key is None
                or self._RENDERER_PREDICATES[sel.predicate_key](
                    {"has_eda_artifact": _has_eda_artifact, "has_preserved_raw_outputs": _has_preserved_raw_outputs}
                )
                for sel in _active_set.renderer_selection
                if sel.builder_key == "eda_compute_sensitivity"
            ),
            False,
        )
        if (
            _eda_templates
            and _has_eda_artifact
            and _eda_rule_written
            and renderer_active("eda_compute_sensitivity", _disabled)
        ):
            _e_eda = _ext["eda_compute_sensitivity"]
            for _eda_tmpl in _eda_templates:
                rule_all_inputs.append(f'"{_eda_tmpl.output_path_template.replace("__OUTPUT_EXT__", _e_eda)}"')
        rule_all_inputs.extend(
            f'"{tmpl.output_path_template.replace("__OUTPUT_EXT__", _ext["model_selection"])}"'
            for tmpl in self._model_selection_templates()
        )
        rule_all_inputs.extend(
            f'"{tmpl.output_path_template.replace("__OUTPUT_EXT__", _ext["dem_processing"])}"'
            for tmpl in self._dem_processing_templates()
        )
        render_rule_input_items = [item for item in rule_all_inputs if not item.startswith('"_status/')]
        rule_all_inputs.extend(_render_plan.rule_all_targets)

        snakefile_content += f"""rule all:
    input:
        {", ".join(rule_all_inputs)}

"""

        # Per-member emit block:
        #   1. Filter members to those with at least one c_run_* flag on
        #      disk (skip emit entirely for un-completed
        #      members, no fingerprint fallback).
        #   2. Under start_with='process': for each (member_id, event_id) with
        #      c_run flag present but d_process flag missing, emit a per-member
        #      per-event process_timeseries rule mirroring the canonical
        #      sensitivity workflow generator (generate_master_snakefile_content).
        #   3. Per-member consolidate input list mixes d_process flags (newly-
        #      emitted process rules) and c_run flags (already-processed
        #      events). Per-member consolidate shell appends --allow-incomplete
        #      ONLY when this member has at least one event that went
        #      through the conditional process emit (truly mixed state);
        #      fully-complete members retain fail-fast behavior.
        #   4. Per-member process_resources_member is computed INSIDE the
        #      loop so per-row cfg overrides (e.g., member-33's bumped
        #      hpc_mem_allocation_for_sim_output_processing_mb for 1.1m DEM)
        #      are honored — mirrors generate_master_snakefile_content.
        # Flag-name builders live in hhemt.constants (single
        # source of truth for new code; some existing sites still
        # hardcode flag names).
        from hhemt.constants import (
            consolidate_analysis_flag,
            member_inputs_fingerprint_flag,
            process_timeseries_flag_per_member,
        )

        # sim_run_flag_per_member is already imported at method scope (in the
        # MEMBER_EVENT_PAIRS block above, for the shared _sub_included_for_reprocess
        # closure); the per-event c_run filter below reuses that binding.
        analysis_dir = self.experiment.analysis_paths.analysis_dir
        analysis_flags: list[str] = []

        for member_id, analysis in self.sensitivity_analysis.members.items():
            # Lockstep sub-inclusion gate (same shared closure as MEMBER_EVENT_PAIRS
            # and completed_member_ids) — keeps the analysis_flags equality check true. A
            # summary-absent sub on the consolidate/render path gets NO per-member
            # consolidate rule (its consolidate_to_datatree would raise
            # FileNotFoundError — there is no per-sub allow_incomplete). The
            # per-EVENT c_run filter below stays on c_run for process rebuild and
            # is intentionally NOT gated here.
            if not _sub_included_for_reprocess(member_id, analysis):
                continue
            member_id_rule = str(member_id).replace(".", "_").replace("-", "_")
            sub_config_args = self._base_builder._get_config_args(
                analysis_config_yaml=analysis.analysis_config_yaml,
                system_config_yaml=analysis._system.system_config_yaml,
            )
            # Per-member process resources sourced from THIS member's
            # cfg (mirrors generate_master_snakefile_content);
            # honors per-member overrides via the `analysis.*` overlay
            # column convention.
            process_resources_member = self._base_builder._build_resource_block(
                partition=analysis.cfg_analysis.hpc_setup_and_analysis_processing_partition,
                runtime_min=analysis.cfg_analysis.hpc_runtime_min_for_sim_output_processing,
                mem_mb=analysis.cfg_analysis.hpc_mem_allocation_for_sim_output_processing_mb,
                nodes=1,
                tasks=1,
                cpus_per_task=2,
            )
            # Walk this member's events, classifying each by on-disk
            # c_run / d_process flag presence.
            consolidate_inputs: list[str] = []
            flags_by_event: dict[str, tuple[int, list[str]]] = {}
            per_event_process_rules: list[str] = []
            had_conditional_process_emit = False
            from hhemt.run_plan import run_plan

            event_ilocs = {
                compute_event_id_slug(analysis._retrieve_weather_indexer_using_integer_index(i)): i
                for i in analysis.df_sims.index
            }
            for entry in run_plan(analysis):
                event_id = entry.scenario_id
                event_iloc = event_ilocs[event_id]
                model_type = entry.adapter_key
                c_run_flag = sim_run_flag_per_member(model_type, str(member_id), event_id)
                d_process_flag = process_timeseries_flag_per_member(model_type, str(member_id), event_id)
                c_run_path = analysis_dir / c_run_flag
                d_process_path = analysis_dir / d_process_flag
                if not c_run_path.exists():
                    continue
                # Missing process outputs re-fire their producer; never depend on a
                # deleted summary as an input of the rule that recreates it.
                if start_with == "process" and not d_process_path.exists():
                    had_conditional_process_emit = True
                    event_id_rule = event_id.replace(".", "_").replace("-", "_")
                    process_rule_name = f"process_{model_type}_member_{member_id_rule}_evt_{event_id_rule}"
                    fingerprint_flag = member_inputs_fingerprint_flag(str(member_id))
                    per_event_process_rules.append(f'''rule {process_rule_name}:
    input:
        "{c_run_flag}",
        "{fingerprint_flag}"
    output: "{d_process_flag}"
    log: "{log_dir_str}/sims/{process_rule_name}.log"
    conda: "{conda_env_path}"
    resources:
{process_resources_member}
    shell:
        """
        mkdir -p {log_dir_str}/sims {log_dir_str} _status
        {self._container_process_prefix}{self._process_python_executable} -m hhemt.process_timeseries_runner \\
            --event-iloc {event_iloc} \\
            {sub_config_args} \\
            --model-type {model_type} \\
            --which {_process_which_for(model_type)} \\
            --compression-level {compression_level} \\
            --flag-output {{output}} \\
            --rule-name {process_rule_name} \\
            --member-id {member_id} \\
            --event-id {event_id} \\
            2>&1 | tee {{log}}
        """

''')
                    consolidate_inputs.append(f'"{d_process_flag}"')
                    flags_by_event.setdefault(event_id, (int(event_iloc), []))[1].append(d_process_flag)
                else:
                    # Either start_with is not 'process', or d_process flag
                    # already exists — consolidate consumes the c_run flag
                    # directly.
                    consolidate_inputs.append(f'"{c_run_flag}"')
                    flags_by_event.setdefault(event_id, (int(event_iloc), []))[1].append(c_run_flag)

            if not consolidate_inputs:
                # This member has zero completed sims;
                # skip emitting the per-member consolidate rule entirely. No
                # fingerprint fallback. The rule_all reconciliation (the completed_member_ids
                # filter on rule all)
                # excludes this member_id from rule_all's input list.
                continue

            # Emit any per-(member, event) process rules first so they sit above
            # the per-member consolidate that depends on them (Snakemake rule
            # order does not affect DAG resolution but readability puts
            # producers above consumers).
            for process_rule_block in per_event_process_rules:
                snakefile_content += process_rule_block

            # DR-20: a member configured for the write-through gets its allocation and one write rule per event with a
            # run flag (the events this Snakefile schedules; the allocation checks every other event is final, DR-17),
            # and its consolidate rule waits for every write-through flag.
            member_write_rules, member_write_flags = self._base_builder._build_member_write_through_rules(
                member_id=member_id,
                member_id_rule=member_id_rule,
                analysis=analysis,
                sub_config_args=sub_config_args,
                scheduled=[(event_id, iloc, flags) for event_id, (iloc, flags) in flags_by_event.items()],
                log_dir_str=log_dir_str,
                conda_env_path=conda_env_path,
                compression_level=compression_level,
            )
            snakefile_content += member_write_rules
            consolidate_inputs.extend(f'"{flag}"' for flag in member_write_flags)

            # Conditional --allow-incomplete: only emit when truly mixed
            # state.
            # Fully-complete members retain consolidate's fail-fast.
            allow_incomplete_line = "            --allow-incomplete \\\n" if had_conditional_process_emit else ""
            analysis_flag = consolidate_analysis_flag(str(member_id))
            analysis_flags.append(analysis_flag)
            prefix = self.sensitivity_analysis.member_prefix
            snakefile_content += f'''rule consolidate_{prefix}{member_id_rule}:
    input: {", ".join(consolidate_inputs)}
    output: "{analysis_flag}"
    log: "{log_dir_str}/sims/consolidate_{prefix}{member_id}.log"
    conda: "{conda_env_path}"
    resources:
{
                self._base_builder._build_resource_block(
                    partition=analysis.cfg_analysis.hpc_setup_and_analysis_processing_partition,
                    runtime_min=analysis.cfg_analysis.hpc_runtime_min_for_analysis_output_consolidation,
                    mem_mb=analysis.cfg_analysis.hpc_mem_allocation_for_sim_output_processing_mb,
                    nodes=1,
                    tasks=1,
                    cpus_per_task=1,
                )
            }
    shell:
        """
        mkdir -p {log_dir_str}/sims {log_dir_str} _status
        {self.python_executable} -m hhemt.consolidate_workflow \\
            {sub_config_args} \\
            --which {which} \\
{allow_incomplete_line}            --compression-level {compression_level} \\
            --flag-output {{output}} \\
            --rule-name consolidate_{prefix}{member_id_rule} \\
            --member-id {member_id} \\
            2>&1 | tee {{log}}
        """

'''

        # Sanity assertion: the per-member loop's member_flags must match the
        # up-front completed_member_ids list — both now gate sub-inclusion on the
        # SAME shared _sub_included_for_reprocess predicate (whole-sub summary-
        # existence on consolidate/render; + rebuildable-on-process). Equality
        # (NOT subset) is the correct invariant: a mismatch in EITHER direction
        # is an integration defect between the two gates. Over-count -> the loop
        # emits a consolidate_{member} flag rule all does not depend on (orphan
        # rule). Under-count -> rule all demands a consolidate_member flag
        # the loop never emitted -> Snakemake MissingInputException at DAG build.
        # Both lists iterate members.items() in the same order, so the
        # order-sensitive list == comparison is exact.
        from hhemt.constants import consolidate_analysis_flag as _cons_flag

        _expected_analysis_flags = [_cons_flag(member_id) for member_id in completed_member_ids]
        if analysis_flags != _expected_analysis_flags:
            raise RuntimeError(
                "generate_reprocess_master_snakefile_content: per-member loop's "
                f"member_flags={analysis_flags!r} does not match the "
                f"up-front completed_member_ids derivation={_expected_analysis_flags!r}; "
                "shared sub-inclusion invariant violated — the per-member consolidate-"
                "emission gate and the completed_member_ids gate must both call "
                "_sub_included_for_reprocess."
            )

        # Master consolidation — aggregates the EMITTED per-member flags into the
        # master flag + sensitivity_datatree.zarr; overwrite + allow-incomplete
        # baked. Uses the central flag-name builder for the master flag.

        snakefile_content += f'''rule experiment_consolidation:
    input: {", ".join([f'"{flag}"' for flag in analysis_flags])}
    output: "{consolidate_experiment_flag()}"
    log: "{log_dir_str}/experiment_consolidation.log"
    conda: "{conda_env_path}"
    resources:
{
            self._base_builder._build_resource_block(
                partition=self.experiment.cfg_analysis.hpc_setup_and_analysis_processing_partition,
                runtime_min=self.experiment.cfg_analysis.hpc_runtime_min_for_analysis_output_consolidation,
                mem_mb=self.experiment.cfg_analysis.hpc_mem_allocation_for_analysis_output_consolidation_mb,
                nodes=1,
                tasks=1,
                cpus_per_task=1,
            )
        }
    shell:
        """
        mkdir -p {log_dir_str}/sims {log_dir_str} _status
        {self.python_executable} -m hhemt.consolidate_workflow \\
            {master_config_args} \\
            --consolidate-sensitivity-analysis-outputs \\
            --allow-incomplete \\
            --which {which} \\
            --compression-level {compression_level} \\
            --flag-output {{output}} \\
            --rule-name experiment_consolidation \\
            2>&1 | tee {{log}}
        """
'''

        # Plot + export + render rules — registry-driven dispatch,
        # identical to the production master (same benchmarking set + the same
        # interleave hook), so the rendered report set is byte-equivalent. The
        # dispatcher running the SAME set on both surfaces makes the
        # historically hand-maintained "byte-equivalent" guarantee structural.
        snakefile_content += self._emit_active_set_plot_rules(
            _active_set,
            input_flag=consolidate_experiment_flag(),
            predicate_inputs={
                "independent_vars": _independent_vars,
                "member_event_pairs_member": member_event_pairs_member,
                "has_eda_artifact": _has_eda_artifact,
                "has_preserved_raw_outputs": _has_preserved_raw_outputs,
                "has_swmm_link_outputs": any(
                    _swmm_family.writes_swmm_outputs(key) for key in self.experiment._get_enabled_model_types()
                ),
            },
            disabled=_disabled,
            interleave_after_unconditional=lambda: self._base_builder._build_export_scenario_status_rule(
                input_flag=consolidate_experiment_flag(),
            ),
        )

        # Render-report rule (wildcarded over format=zip|html), matching the
        # production master generator.
        render_inputs_str = ",\n        ".join(render_rule_input_items)
        snakefile_content += f'''
rule render_report:
    input:
        {render_inputs_str}
{_render_plan.rule_head(log_dir_str)}
    resources:
{
            self._base_builder._build_resource_block(
                partition=self.experiment.cfg_analysis.hpc_setup_and_analysis_processing_partition,
                runtime_min=30,
                mem_mb=self.experiment.cfg_analysis.mem_gb_per_cpu * 1000,
                nodes=1,
                tasks=1,
                cpus_per_task=1,
            )
        }
    shell:
        """
        {self.python_executable} -m hhemt.render_report_runner \\
            {master_config_args}{self._base_builder._report_config_args()} \\
{_render_plan.format_shell_line}            --reprocess \\
            2>&1 | tee {{log}}
        """
'''

        return snakefile_content

    def _eda_rule_spec_templates(self) -> tuple:
        """The active set's ``eda_compute_sensitivity`` rule_spec_templates, or ().

        Delegates to ``_reporting_sets.eda_rule_spec_templates`` — the registry-side
        single source, shared with ``analysis_validation.check_eda_calc_ran``.

        SINGLE SOURCE for both the rule emission
        (``_build_plot_rule_block_eda_compute_sensitivity``) and the two rule all /
        render_report enumeration sites, so an N-figure EDA family cannot desync its
        emitted rules from its ``rule all`` entries. Returns () for a set whose
        selection carries no EDA renderer (default / benchmarking), which is what keeps
        those sets byte-identical.
        """
        from hhemt.report_renderers._reporting_sets import eda_rule_spec_templates

        return eda_rule_spec_templates(self._resolve_active_reporting_set(self.experiment))

    def _build_plot_rule_block_eda_compute_sensitivity(self, *, ctx: RuleEmissionContext | None = None) -> str:
        """Generate the EDA adapter plot rules for the active reporting set.

        Emits ONE report()-annotated rule PER ``RuleSpecTemplate`` carried by the active
        set's ``eda_compute_sensitivity`` selection — one figure for
        ``compute_sensitivity``, four for ``dem_resolution``. Each rule shells out to
        ``_cli eda_compute_sensitivity``, whose ``render()`` scopes itself to the single
        figure whose canonical plot ID equals the rule's output stem and delegates to
        ``eda/_plotting.render_eda_plots`` — the renderer self-declares its data sources
        via ``emit_plot_with_sources``, so the rule's ``source_paths`` here feeds only the
        caption Sources block. Gated on the has_eda_artifact predicate at the dispatcher,
        so it fires only when the master carries an EDA artifact.

        Registry-read: rule name, output path, caption/category/labels, wildcards,
        resources and log path all come from the registry template rather than being
        hardcoded here — the ReportingSet registry is the single source of renderer
        selection. For ``compute_sensitivity`` the
        registry values reproduce the previously-hardcoded literals byte-for-byte EXCEPT
        the log path, which is deliberately reconciled ``logs/`` -> ``_logs/`` (this
        builder was the lone outlier; the registry template and every other rule already
        used ``_logs/``).
        """
        if ctx is None:
            ctx = self._base_builder._make_rule_emission_context(
                static_backend=self._base_builder._get_report_cfg_static_backend()
            )
        out = ""
        for tmpl in self._eda_rule_spec_templates():
            spec = RuleSpec(
                rule_name=tmpl.rule_name,
                renderer_module=tmpl.renderer_module,
                input_flags=(consolidate_experiment_flag(),),
                output_path_template=tmpl.output_path_template,
                source_paths=(),
                sources_from_manifest=True,
                wildcards=tmpl.wildcards,
                extra_cli_flags=(),
                extra_params=(),
                report_kwargs=dict(tmpl.report_kwargs),
                resources_yaml=tmpl.resources_yaml,
                log_path_template=tmpl.log_path_template,
                input_label="master",
            )
            out += _emit_plot_rule(spec, ctx)
        return out

    def _build_plot_rule_block_sensitivity_benchmarking(
        self, independent_vars: list[str], *, ctx: RuleEmissionContext | None = None
    ) -> str:
        """Generate the sensitivity benchmarking plot rule, wildcarded over independent_var.

        Charset validation for independent_var names is upstream, in
        ``validate_sensitivity_independent_vars()`` (reached from
        ``validate_active_reporting_set`` at ``analysis.run()`` entry); names reaching here are guaranteed
        Snakemake-safe.

        The caption's Sources block is read from the figure's manifest when the report is built.
        """
        if ctx is None:
            ctx = self._base_builder._make_rule_emission_context(
                static_backend=self._base_builder._get_report_cfg_static_backend()
            )
        helpers = f"""
INDEPENDENT_VARS = {independent_vars!r}
"""
        spec = RuleSpec(
            rule_name="plot_sensitivity_benchmarking",
            renderer_module="sensitivity_benchmarking",
            input_flags=(consolidate_experiment_flag(),),
            # scenario_status.csv carries the OBSERVED per-sim device identity this
            # figure groups on. It is written by the separate `export_scenario_status`
            # rule, so without it as a declared input the read is unordered -- the same
            # defect class as the errors_and_warnings read-model.
            additional_inputs=("scenario_status.csv",),
            output_path_template=_plot_output_template(
                renderer_kind="benchmarking",
                subdir="plots/sensitivity/benchmarking",
                descriptor="{independent_var}.vs.total",
            ),
            source_paths=(),
            sources_from_manifest=True,
            wildcards=("independent_var",),
            extra_cli_flags=("--independent-var {wildcards.independent_var}",),
            extra_params=(),
            report_kwargs={
                # SOURCED from the registry, not restated. This method previously carried a
                # byte-identical hand-written copy, so a registry edit reached the
                # bundle path (which harvests the registry) and NOT the master path (which
                # did not) -- the whole labels channel was inert on the only path where the
                # benchmarking figure exists. Two strings that must agree is the condition.
                **_registry_report_kwargs("plot_sensitivity_benchmarking"),
            },
            resources_yaml="mem_mb=4000, time_min=10",
            log_path_template="logs/plots/sensitivity_benchmarking_{independent_var}.log",
        )
        # plot_sensitivity_benchmarking honors the backend-resolved extension via
        # __OUTPUT_EXT__ substitution in _emit_plot_rule, matching the pattern
        # used by every other chart-renderer rule.
        spec_with_label = RuleSpec(**{**spec.__dict__, "input_label": "master"})
        return helpers + _emit_plot_rule(spec_with_label, ctx)

    def _build_plot_rule_block_per_sim_per_member(self, *, ctx: RuleEmissionContext | None = None) -> str:
        """Generate per-member per-event plot rules for the sensitivity master Snakefile.

        Shows every member's panels side by side, so identical-looking panels
        across members act as a QC signal. For each (member_id, event_id) pair in
        MEMBER_EVENT_PAIRS, emits two plot rules: peak_flood_depth + conduit_flow.
        Both rules dispatch the per-sim renderer with `--member-id {wildcards.member_id}`
        + `--event-iloc {params.event_iloc}` so the renderer (via _cli.py
        member routing) resolves the member from the master and
        operates on per-member-scoped scenario data.

        ILOC_BY_EVENT_ID_BY_MEMBER is emitted as a master-Snakefile global to map
        (member_id, event_id) -> event_iloc for the renderer dispatch.
        """
        from hhemt.scenario import compute_event_id_slug

        if ctx is None:
            ctx = self._base_builder._make_rule_emission_context(
                static_backend=self._base_builder._get_report_cfg_static_backend()
            )

        iloc_by_event_id_by_member: dict[str, dict[str, int]] = {}
        for member_id, sub in all_members_for_reading_of(self.sensitivity_analysis).items():
            iloc_by_event_id_by_member[str(member_id)] = {}
            for event_iloc in sub.df_sims.index:
                ev = sub._retrieve_weather_indexer_using_integer_index(event_iloc)
                event_id = compute_event_id_slug(ev)
                iloc_by_event_id_by_member[str(member_id)][event_id] = int(event_iloc)

        helpers = f"""
ILOC_BY_EVENT_ID_BY_MEMBER = {iloc_by_event_id_by_member!r}
{LABEL_GLOBALS_BLOCK}
"""
        flood_spec = RuleSpec(
            rule_name="plot_per_sim_per_member_peak_flood_depth",
            renderer_module="per_sim_per_member_peak_flood_depth",
            input_flags=(consolidate_experiment_flag(),),
            output_path_template=_plot_output_template(
                renderer_kind="peak_flood_depth",
                subdir="plots/sensitivity/per_sim/member-{member_id}/{event_id}",
                member_id="{member_id}",
                event_id="{event_id}",
            ),
            source_paths=(),
            sources_from_manifest=True,
            wildcards=("member_id", "event_id"),
            extra_cli_flags=(
                "--member-id {wildcards.member_id}",
                "--event-iloc {params.event_iloc}",
            ),
            extra_params=(("event_iloc", "lambda w: ILOC_BY_EVENT_ID_BY_MEMBER[w.member_id][w.event_id]"),),
            report_kwargs={
                # SOURCED from the registry -- see _registry_report_kwargs.
                **_registry_report_kwargs("plot_per_sim_per_member_peak_flood_depth"),
            },
            resources_yaml="mem_mb=4000, time_min=15",
            log_path_template="logs/plots/per_sim_per_member_peak_flood_depth_member-{member_id}_{event_id}.log",
            input_label="master",
        )
        # NB: the underlying renderer module is `per_sim_peak_flood_depth`
        # (not `per_sim_per_member_peak_flood_depth`) — member-routing is via the
        # --member-id flag. The renderer_module field is also used by
        # _output_ext_for; emit the correct shell-side module name via a
        # local RuleSpec that overrides renderer_module just for emission.
        flood_emit = RuleSpec(**{**flood_spec.__dict__, "renderer_module": "per_sim_peak_flood_depth"})
        conduit_spec = RuleSpec(
            rule_name="plot_per_sim_per_member_conduit_flow",
            renderer_module="per_sim_per_member_conduit_flow",
            input_flags=(consolidate_experiment_flag(),),
            output_path_template=_plot_output_template(
                renderer_kind="conduit_flow",
                subdir="plots/sensitivity/per_sim/member-{member_id}/{event_id}",
                member_id="{member_id}",
                event_id="{event_id}",
            ),
            source_paths=(),
            sources_from_manifest=True,
            wildcards=("member_id", "event_id"),
            extra_cli_flags=(
                "--member-id {wildcards.member_id}",
                "--event-iloc {params.event_iloc}",
            ),
            extra_params=(("event_iloc", "lambda w: ILOC_BY_EVENT_ID_BY_MEMBER[w.member_id][w.event_id]"),),
            report_kwargs={
                # SOURCED from the registry -- see _registry_report_kwargs.
                **_registry_report_kwargs("plot_per_sim_per_member_conduit_flow"),
            },
            resources_yaml="mem_mb=4000, time_min=15",
            log_path_template="logs/plots/per_sim_per_member_conduit_flow_member-{member_id}_{event_id}.log",
            input_label="master",
        )
        conduit_emit = RuleSpec(**{**conduit_spec.__dict__, "renderer_module": "per_sim_conduit_flow"})
        # Conduit flow is SWMM-derived and not applicable to a TRITON-only
        # analysis. This is the EMISSION half; the ENUMERATION half is the same
        # predicate inside _per_sim_per_member_rule_all_inputs. Both read
        # _get_enabled_model_types() so they cannot disagree — a renderer dropped
        # from emission but left enumerated yields MissingInputException, and the
        # inverse yields an orphan rule.
        _swmm = any(_swmm_family.writes_swmm_outputs(key) for key in self.experiment._get_enabled_model_types())
        out = helpers + _emit_plot_rule(flood_emit, ctx)
        if _swmm:
            out += _emit_plot_rule(conduit_emit, ctx)
        return out

    def _reconcile_sensitivity_alive(self) -> tuple[dict[str, str], dict[str, str]]:
        """Reconcile in-flight sensitivity sims across all member dirs.

        Sensitivity markers live under each member's own ``analysis_dir``
        (``master/members/{analysis_id}``), not the master dir — so the
        master-dir reconcile would miss them. This sweeps every
        member dir and returns two maps keyed by sentinel rule_token:
        ``alive_by_token`` (token -> slurm_jobid) for the run-vs-wait branch in
        :meth:`generate_master_snakefile_content`, and ``alive_token_to_dir``
        (token -> member dir str) so each wait-rule polls the directory
        where its markers actually land.

        """
        alive_by_token: dict[str, str] = {}
        alive_token_to_dir: dict[str, str] = {}
        for _sub in self.sensitivity_analysis.members.values():  # type: ignore[attr-defined]
            _sub_dir = _sub.analysis_paths.analysis_dir
            for _tok, _jid in self._base_builder._reconcile_inflight_submissions(analysis_dir=_sub_dir):
                alive_by_token[_tok] = _jid
                alive_token_to_dir[_tok] = str(_sub_dir)
        return alive_by_token, alive_token_to_dir

    def _write_queued_sentinels_sensitivity(self, alloc_jobid: str | None) -> None:
        """PENDING-recovery writer for the sensitivity path: write
        _status/_queued/{simulation_{key}_member_{member_id}_evt-{event_id}}.json under EACH
        member's OWN analysis_dir (sensitivity markers/sentinels live per-sub,
        the master-dir reconcile would miss them), for the full planned
        per-sub sim-token set, AFTER submit-success. The sensitivity sentinel token is
        per-(member_id, key, event_id), including the adapter-key segment (matching
        run_simulation_runner.py's _rule_token when args.member_id is set, and the
        generate_master_snakefile_content emission gate). Toolkit-owns-sbatch (1_job)
        records the master allocation jobid; executor-owns-sbatch (batch_job) null.
        Delegates the atomic compare-and-write to the base builder's writer so the
        mtime-preserving contract is single-sourced."""
        from hhemt.run_plan import run_plan

        for member_id, sub in self.sensitivity_analysis.members.items():
            tokens = [
                f"simulation_{entry.adapter_key}_member_{member_id}_evt-{entry.scenario_id}" for entry in run_plan(sub)
            ]
            self._base_builder._write_queued_sentinels(tokens, alloc_jobid, sub.analysis_paths.analysis_dir)

    def _write_master_snakefile(
        self,
        snakefile_path: Path,
        content: str,
        *,
        override_clear_raw: ClearRawValue | None,
    ) -> None:
        """Write the master Snakefile and, for the production one, record its clear-raw value.

        ``utils.report_rule_figure_stems`` has to know which ``plots/eda/`` figures the
        production ``Snakefile`` has rules for, and a ``render_report`` that runs as a
        separate process never holds this run's ``override_clear_raw``. So the value the
        generator resolved (the override, else the config) is persisted to
        ``_status/resolved_clear_raw.json`` beside the Snakefile it describes.

        Only a write of the production ``Snakefile`` records. ``_resolve_snakefile_path``
        sends a rehearsal to ``Snakefile.dryrun`` once a production file exists; recording
        that write would make the record describe a Snakefile nobody will run, so a
        ``--dry-run`` under a different clear-raw would change what the next
        ``render_report`` believes. The Snakefile is written first, so a failed write
        leaves the previous record, which still describes the previous Snakefile.
        """
        _write_snakefile_atomic(snakefile_path, content)
        analysis_dir = self.experiment.analysis_paths.analysis_dir
        if snakefile_path == Path(analysis_dir) / "Snakefile":
            resolved = override_clear_raw if override_clear_raw is not None else self.experiment.cfg_analysis.clear_raw
            write_resolved_clear_raw_record(analysis_dir, resolved)

    def submit_workflow(
        self,
        mode: Literal["local", "slurm", "auto"] = "auto",
        # setup stuff
        process_system_level_inputs: bool = True,
        overwrite_system_inputs: bool = False,
        run_setup_phase: bool = True,
        recompile_if_already_done_successfully: bool = False,
        # ensemble run stuff
        prepare_scenarios: bool = True,
        overwrite_scenario_if_already_set_up: bool = False,
        rerun_swmm_hydro_if_outputs_exist: bool = False,
        process_timeseries: bool = True,
        which: Literal["TRITON", "SWMM", "both"] = "both",
        compression_level: int = 5,
        pickup_where_leftoff: bool = True,
        debug: bool = False,
        wait_for_completion: bool = False,  # relevant for slurm jobs only
        dry_run: bool = False,
        verbose: bool = True,
        overrides: "RunOverrides | None" = None,
        override_report_formats: list[str] | None = None,
        extra_sbatch_args: list[str] | None = None,
        snakemake_diagnostics: SnakemakeDiagnostics | None = None,
    ) -> dict:
        """
        Submit sensitivity analysis workflow using Snakemake.

        This orchestrates multiple member workflows and a final master
        consolidation step that combines all member outputs.
        If multi_sim_run_method is "1_job_many_srun_tasks", submits as a single SLURM
        job with multiple srun tasks inside.

        Parameters
        ----------
        mode : Literal["local", "slurm", "auto"]
            Execution mode, read only for a ``multi_sim_run_method="local"`` config: the
            ``1_job_many_srun_tasks`` and ``batch_job`` branches route by that method and
            return before it is read. There ``"auto"`` becomes ``"local"`` from the config,
            never from SLURM environment variables.
        process_system_level_inputs : bool
            If True, process system-level inputs (DEM, Mannings)
        overwrite_system_inputs : bool
            If True, overwrite existing system input files
        run_setup_phase : bool
            Accepted for signature parity and inert on the generated workflow: the
            master Snakefile generator carries no read of the parameter, so the parameter changes no emitted
            rule. The parameter compiles nothing, because no emitted setup rule carries a
            ``--compile-*`` flag and the rule asserts the solver tier rather than
            building the solver. In container mode the rule performs no such check, because the
            SIF carries the binary. Its one surviving effect is the ``phases_completed`` roll-up
            reported by ``TRITONSWMM_analysis.run()``, which lists ``"setup"`` when this
            or ``process_system_level_inputs`` is True.
        recompile_if_already_done_successfully : bool
            Forwarded to the generated setup rule's ``hhemt.setup_workflow``
            invocation as ``--recompile-if-already-done``, where the flag has no reachable
            consumer: each of that module's three pass-downs to ``TRITONSWMM_system``
            sits behind an ``args.compile_*`` gate that no emitted rule sets.
            The parameter itself is NOT dead —
            ``TRITONSWMM_system.compile_TRITON_SWMM`` / ``compile_TRITON_only`` /
            ``compile_SWMM`` each read it — but only when called directly, never
            through this workflow.
        prepare_scenarios : bool
            If True, prepare scenarios before running
        overwrite_scenario_if_already_set_up : bool
            If True, overwrite existing scenarios
        rerun_swmm_hydro_if_outputs_exist : bool
            If True, rerun SWMM hydrology model even if outputs exist
        process_timeseries : bool
            If True, process timeseries outputs after simulations
        which : Literal["TRITON", "SWMM", "both"]
            Which outputs to process
        overrides : RunOverrides | None
            Runtime override carrier (``clear_raw``, ``hpc_total_nodes``,
            ``hpc_restart_times_simulate/other``); ``None`` reads every value from
            the config. Threaded to the composed base builder.
        compression_level : int
            Compression level for output files (0-9)
        pickup_where_leftoff : bool
            If True, resume simulations from last checkpoint
        debug : bool
            The run's ``--debug`` flag, emitted as ``--debug`` on every run-simulation rule
            shell when True and on none when False, so the runner can make a coupled clean
            start keep the previous run's snapshot files.
        dry_run : bool
            If True, only perform a dry run and return that result
        verbose : bool
            If True, print progress messages

        Returns
        -------
        dict
            Status dictionary with keys:
            - success: bool
            - mode: str
            - snakefile_path: Path
            - message: str
        """
        # Stash diagnostics on the base builder so the cmd-arg sites
        # (run_snakemake_local, _run_snakemake_slurm_detached,
        # _validate_batch_job_dry_run on _base_builder) pick them up.
        self._base_builder._active_snakemake_diagnostics = snakemake_diagnostics or SnakemakeDiagnostics()

        # Retry overrides: the sensitivity path emits
        # rules via _base_builder (generate_snakemake_config global baseline +
        # _resolved_simulate_retries on the simulation_{key}_member rules), so stash the
        # override knobs there, mirroring the diagnostics stash above.
        if overrides is None:
            from .orchestration import RunOverrides

            overrides = RunOverrides()
        # Unpack the carrier into the same local/instance names the rest of this
        # method (and _base_builder's consume sites) already read — byte-identical downstream.
        override_clear_raw = overrides.clear_raw
        override_hpc_total_nodes = overrides.hpc_total_nodes
        self._base_builder._override_hpc_restart_times_simulate = overrides.hpc_restart_times_simulate
        self._base_builder._override_hpc_restart_times_other = overrides.hpc_restart_times_other

        # Check if we should use 1-job mode based on config
        multi_sim_method = self.experiment.cfg_analysis.multi_sim_run_method

        sim_resources = self.experiment._resource_manager._get_simulation_resource_requirements()
        n_gpus_per_sim = sim_resources["n_gpus"]
        if n_gpus_per_sim > 0 and not self.system.gpu_compilation_backend:
            raise ConfigurationError(
                field="gpu_compilation_backend",
                message=(
                    "Sensitivity analysis requests GPUs (n_gpus > 0) but system config "
                    "has gpu_compilation_backend unset. Set gpu_compilation_backend to "
                    "CUDA/HIP or set n_gpus: 0 in members."
                ),
                config_path=self.system.system_config_yaml,
            )

        if override_hpc_total_nodes is not None and multi_sim_method != "1_job_many_srun_tasks":
            raise ConfigurationError(
                field="override_hpc_total_nodes",
                message=(
                    f"override_hpc_total_nodes is only valid when multi_sim_run_method='1_job_many_srun_tasks', "
                    f"but current method is '{multi_sim_method}'."
                ),
                config_path=None,
            )

        if extra_sbatch_args is not None and multi_sim_method != "1_job_many_srun_tasks":
            raise ConfigurationError(
                field="extra_sbatch_args",
                message=(
                    f"extra_sbatch_args is only valid when multi_sim_run_method='1_job_many_srun_tasks' "
                    f"(it appends #SBATCH lines to the generated run_workflow_1job.sh), "
                    f"but current method is '{multi_sim_method}'."
                ),
                config_path=None,
            )

        if multi_sim_method == "1_job_many_srun_tasks":
            # Always submit a batch job for 1-job mode
            if verbose:
                print(
                    "[Snakemake] Using 1-job many-srun-tasks mode for sensitivity analysis",
                    flush=True,
                )

            # Reconcile in-flight submissions per member before the Snakefile build.
            alive_by_token, alive_token_to_dir = self._reconcile_sensitivity_alive()
            # Generate master Snakefile
            master_snakefile_content = self.generate_master_snakefile_content(
                which=which,
                compression_level=compression_level,
                process_system_level_inputs=process_system_level_inputs,
                overwrite_system_inputs=overwrite_system_inputs,
                recompile_if_already_done_successfully=recompile_if_already_done_successfully,
                prepare_scenarios=prepare_scenarios,
                overwrite_scenario_if_already_set_up=overwrite_scenario_if_already_set_up,
                rerun_swmm_hydro_if_outputs_exist=rerun_swmm_hydro_if_outputs_exist,
                process_timeseries=process_timeseries,
                override_clear_raw=override_clear_raw,
                pickup_where_leftoff=pickup_where_leftoff,
                debug=debug,
                override_report_formats=override_report_formats,
                alive_by_token=alive_by_token,
                alive_token_to_dir=alive_token_to_dir,
            )

            master_snakefile_path = _resolve_snakefile_path(
                self.experiment.analysis_paths.analysis_dir, dry_run=dry_run
            )
            self._write_master_snakefile(
                master_snakefile_path, master_snakefile_content, override_clear_raw=override_clear_raw
            )

            if verbose:
                print(
                    f"[Snakemake] Generated master Snakefile: {master_snakefile_path}",
                    flush=True,
                )

            # Create required directories
            analysis_dir = self.experiment.analysis_paths.analysis_dir
            (analysis_dir / "_status").mkdir(parents=True, exist_ok=True)
            self.analysis_paths.analysis_log_directory.mkdir(parents=True, exist_ok=True)
            (self.analysis_paths.analysis_log_directory / "sims").mkdir(parents=True, exist_ok=True)

            # Always perform a dry run validation first
            dry_run_result = self._base_builder._validate_single_job_dry_run(
                snakefile_path=master_snakefile_path,
                analysis=self.experiment,
                verbose=verbose,
                override_hpc_total_nodes=override_hpc_total_nodes,
            )

            if dry_run:
                # Override mode to indicate intended execution context
                dry_run_result["mode"] = "single_job"
                self.sensitivity_analysis._update_experiment_log()
                return dry_run_result

            result = self._base_builder._submit_single_job_workflow(
                snakefile_path=master_snakefile_path,
                verbose=verbose,
                wait_for_completion=wait_for_completion,
                override_hpc_total_nodes=override_hpc_total_nodes,
                extra_sbatch_args=extra_sbatch_args,
                # The _queued/ record is written at launch-success inside the helper, not
                # here -- this call blocks for the whole run under
                # wait_for_completion=True. _write_queued_sentinels_sensitivity
                # already has the (str | None) -> None shape, so it is passed by
                # reference with no lambda.
                on_launch=self._write_queued_sentinels_sensitivity,
            )

            self.sensitivity_analysis._update_experiment_log()
            return result

        if multi_sim_method == "batch_job":
            if verbose:
                print(
                    "[Snakemake] Using batch_job orchestration mode for sensitivity analysis",
                    flush=True,
                )

            # Reconcile in-flight submissions per member before the Snakefile build.
            alive_by_token, alive_token_to_dir = self._reconcile_sensitivity_alive()
            master_snakefile_content = self.generate_master_snakefile_content(
                which=which,
                compression_level=compression_level,
                process_system_level_inputs=process_system_level_inputs,
                overwrite_system_inputs=overwrite_system_inputs,
                recompile_if_already_done_successfully=recompile_if_already_done_successfully,
                prepare_scenarios=prepare_scenarios,
                overwrite_scenario_if_already_set_up=overwrite_scenario_if_already_set_up,
                rerun_swmm_hydro_if_outputs_exist=rerun_swmm_hydro_if_outputs_exist,
                process_timeseries=process_timeseries,
                override_clear_raw=override_clear_raw,
                pickup_where_leftoff=pickup_where_leftoff,
                debug=debug,
                override_report_formats=override_report_formats,
                alive_by_token=alive_by_token,
                alive_token_to_dir=alive_token_to_dir,
            )

            master_snakefile_path = _resolve_snakefile_path(
                self.experiment.analysis_paths.analysis_dir, dry_run=dry_run
            )
            self._write_master_snakefile(
                master_snakefile_path, master_snakefile_content, override_clear_raw=override_clear_raw
            )

            if verbose:
                print(
                    f"[Snakemake] Generated master Snakefile: {master_snakefile_path}",
                    flush=True,
                )

            analysis_dir = self.experiment.analysis_paths.analysis_dir
            (analysis_dir / "_status").mkdir(parents=True, exist_ok=True)
            self.analysis_paths.analysis_log_directory.mkdir(parents=True, exist_ok=True)
            (self.analysis_paths.analysis_log_directory / "sims").mkdir(parents=True, exist_ok=True)

            dry_run_result = self._base_builder._validate_batch_job_dry_run(
                snakefile_path=master_snakefile_path,
                verbose=verbose,
            )

            _raise_if_dry_run_failed(dry_run_result, phase="sensitivity_batch_job")

            if dry_run:
                self.sensitivity_analysis._update_experiment_log()
                return dry_run_result

            result = self._base_builder._submit_tmux_workflow(
                snakefile_path=master_snakefile_path,
                verbose=verbose,
                wait_for_completion=wait_for_completion,
                # The _queued/ record is written at launch-success inside the helper. The
                # sensitivity writer records a null jobid on the executor-owns-sbatch
                # path, so the argument the helper passes is ignored by design.
                on_launch=self._write_queued_sentinels_sensitivity,
                # Same contract as the multisim site: alive_by_token is the reconcile
                # result that drove this Snakefile's wait-rule substitution.
                adopted_token_count=len(alive_by_token),
            )

            self.sensitivity_analysis._update_experiment_log()
            return result

        # Standard workflow submission (existing logic)
        # Detect execution mode
        if mode == "auto":
            # Config, not environment — see the sibling note in
            # SnakemakeWorkflowBuilder.submit_workflow. The 1_job_many_srun_tasks
            # and batch_job branches return above, so this line is reachable ONLY
            # with multi_sim_run_method == "local".
            mode = "local"

        # The sensitivity plot-rule builders call
        # self._base_builder._make_rule_emission_context, so the resolved locus
        # must land on the BASE builder (not on this
        # SensitivityAnalysisWorkflowBuilder). Set post-resolution /
        # pre-generate_master so a `local` dispatch-family sensitivity run under
        # `--executor slurm` gives its CPU report-tail plot rungs the CPU
        # partition. The 1_job / batch_job branches above are `!= "local"` and
        # already emit the partition (byte-identical).
        self._base_builder._resolved_execution_locus = mode

        if verbose:
            print(
                f"[Snakemake] Submitting sensitivity analysis workflow in {mode} mode",
                flush=True,
            )

        # Reconcile in-flight submissions per member before the Snakefile build.
        alive_by_token, alive_token_to_dir = self._reconcile_sensitivity_alive()
        # Generate master Snakefile with flattened hierarchy
        # (no nested Snakemake calls - all rules in one file)
        master_snakefile_content = self.generate_master_snakefile_content(
            which=which,
            compression_level=compression_level,
            process_system_level_inputs=process_system_level_inputs,
            overwrite_system_inputs=overwrite_system_inputs,
            recompile_if_already_done_successfully=recompile_if_already_done_successfully,
            prepare_scenarios=prepare_scenarios,
            overwrite_scenario_if_already_set_up=overwrite_scenario_if_already_set_up,
            rerun_swmm_hydro_if_outputs_exist=rerun_swmm_hydro_if_outputs_exist,
            process_timeseries=process_timeseries,
            override_clear_raw=override_clear_raw,
            pickup_where_leftoff=pickup_where_leftoff,
            debug=debug,
            override_report_formats=override_report_formats,
            alive_by_token=alive_by_token,
            alive_token_to_dir=alive_token_to_dir,
        )

        master_snakefile_path = _resolve_snakefile_path(self.experiment.analysis_paths.analysis_dir, dry_run=dry_run)
        self._write_master_snakefile(
            master_snakefile_path, master_snakefile_content, override_clear_raw=override_clear_raw
        )

        if verbose:
            print(
                f"[Snakemake] Generated master Snakefile: {master_snakefile_path}",
                flush=True,
            )

        # Create required directories BEFORE Snakemake DAG construction
        # (onstart: in Snakefile runs AFTER DAG parsing, too late for file validation)
        analysis_dir = self.experiment.analysis_paths.analysis_dir
        (analysis_dir / "_status").mkdir(parents=True, exist_ok=True)
        self.experiment.analysis_paths.simlog_directory.mkdir(parents=True, exist_ok=True)

        if verbose:
            print(
                f"[Snakemake] Created required directories (_status, {self.experiment.analysis_paths.simlog_directory})",  # noqa: E501
                flush=True,
            )

        # Always perform a dry run first
        if mode == "local":
            dry_run_result = self._base_builder.run_snakemake_local(
                snakefile_path=master_snakefile_path,
                verbose=verbose,
                dry_run=True,
            )
        else:  # slurm
            dry_run_result = self._base_builder._run_snakemake_slurm_detached(
                snakefile_path=master_snakefile_path,
                verbose=verbose,
                wait_for_completion=True,
                dry_run=True,
            )

        _raise_if_dry_run_failed(dry_run_result, phase=f"sensitivity_{mode}")

        if dry_run:
            self.sensitivity_analysis._update_experiment_log()
            return dry_run_result

        # Submit workflow based on mode
        if mode == "local":
            result = self._base_builder.run_snakemake_local(
                snakefile_path=master_snakefile_path,
                verbose=verbose,
                dry_run=False,
            )
        else:  # slurm
            result = self._base_builder._run_snakemake_slurm_detached(
                snakefile_path=master_snakefile_path,
                verbose=verbose,
                wait_for_completion=wait_for_completion,
                dry_run=False,
            )

        # Print snakemake log file location if available
        if verbose and result.get("snakemake_logfile") is not None and not wait_for_completion:
            print(
                "[Snakemake] Sensitivity analysis workflow submitted in background.",
                flush=True,
            )
            print(
                f"[Snakemake] Monitor progress with: tail -f {result.get('snakemake_logfile')}",
                flush=True,
            )

        self.sensitivity_analysis._update_experiment_log()
        return result

    def submit_reprocess_workflow(
        self,
        *,
        start_with: Literal["process", "consolidate", "render"] = "consolidate",
        execution_mode: Literal["auto", "local", "slurm"] = "auto",
        which: Literal["TRITON", "SWMM", "both"] = "both",
        compression_level: int = 5,
        claimed_driver_id: str | None = None,
        dry_run: bool = False,
        verbose: bool = True,
        override_report_formats: list[str] | None = None,
    ) -> dict:
        """Submit a reprocess-scoped master Snakefile for the sensitivity master.

        Sibling to :meth:`submit_workflow`. Writes the scoped master Snakefile
        to ``{analysis_dir}/Snakefile.reprocess`` via
        :meth:`generate_reprocess_master_snakefile_content` (overwrite baked),
        runs the in-flight submission reconciliation guard
        (``_pre_snakemake_invocation_guards``), and invokes Snakemake with
        ``--rerun-triggers mtime`` so downstream rules only re-fire when
        their outputs are missing or older than their inputs.

        The reprocess driver shares ``analysis_dir/.snakemake/`` with the run
        path and uses ``--nolock`` so it coexists with queued/running SLURM
        sim workers without touching the shared lock; the master
        ``_status/_orchestrator/`` liveness gate (not the Snakemake lock) is
        the concurrency authority and refuses fast only when a live
        orchestration driver for this master analysis exists.

        Parameters
        ----------
        start_with
            Stage to re-fire from. ``"consolidate"`` (default) emits per-member
            consolidate rules consuming ``c_run_*`` flags directly. ``"process"``
            additionally emits per-(member_id, event_id) process_timeseries rules
            for events whose ``d_process_*`` flag is missing on disk, so partial
            process-step state (sim ran, summary zarrs missing) can be recovered
            without invoking the normal workflow's ``run``. The per-member
            consolidate shell adds ``--allow-incomplete`` only for members
            in truly-mixed state; fully-complete members retain
            fail-fast behavior. ``"render"`` skips per-member consolidate emission
            entirely (handled by the upstream invalidation in
            :meth:`TRITONSWMM_sensitivity_analysis.reprocess`).
        execution_mode
            ``"auto"`` (default) resolves from config via ``resolve_execution_locus``
            (never from the SLURM environment); ``"local"`` / ``"slurm"`` force the mode.
        which
            ``"both"`` / ``"TRITON"`` / ``"SWMM"`` — threaded into the
            consolidate rule shells' ``--which`` flag.
        compression_level
            Compression level (0-9) for the consolidate rule shells.
        dry_run
            If True, runs ``snakemake --dry-run`` only.
        verbose
            If True, print progress messages.
        override_report_formats
            Optional list of report formats to render. ``None`` (default) reads
            ``report.interactive.report_html_mode``; a list overrides it.

        Returns
        -------
        dict
            Status dictionary with the same keys and value types as
            :meth:`SnakemakeWorkflowBuilder.submit_reprocess_workflow`.
        """
        # Effective execution mode dispatch — mirror the analysis-level
        # reprocess auto-detect.
        mode: Literal["local", "slurm"] = resolve_execution_locus(
            execution_mode, self.experiment.cfg_analysis.multi_sim_run_method
        )

        if verbose:
            print(
                f"[Snakemake] Submitting sensitivity master reprocess workflow "
                f"(start_with={start_with!r}, mode={mode})",
                flush=True,
            )

        # Emit the scoped master Snakefile.
        snakefile_content = self.generate_reprocess_master_snakefile_content(
            which=which,
            compression_level=compression_level,
            override_report_formats=override_report_formats,
            start_with=start_with,
        )
        analysis_dir = self.experiment.analysis_paths.analysis_dir
        snakefile_path = analysis_dir / "Snakefile.reprocess"
        (analysis_dir / "_status").mkdir(parents=True, exist_ok=True)
        self.analysis_paths.analysis_log_directory.mkdir(parents=True, exist_ok=True)
        (self.analysis_paths.analysis_log_directory / "sims").mkdir(parents=True, exist_ok=True)
        _write_snakefile_atomic(snakefile_path, snakefile_content)
        if verbose:
            print(
                f"[Snakemake] Reprocess master Snakefile generated: {snakefile_path}",
                flush=True,
            )

        # Logs.
        logs_dir = self.analysis_paths.analysis_log_directory
        logfile_name = (
            "snakemake_sensitivity_reprocess_dry_run.log" if dry_run else "snakemake_sensitivity_reprocess.log"
        )
        snakemake_logfile = logs_dir / logfile_name

        # Build the snakemake command. Reuses the base builder's snakemake
        # command builder + --rerun-triggers mtime.
        cmd_args = self._base_builder._get_snakemake_base_cmd() + [
            "--snakefile",
            str(snakefile_path),
            "--rerun-triggers",
            "mtime",
            "--nolock",
        ]

        if mode == "local":
            local_cores = self.experiment.cfg_analysis.local_cpu_cores_for_workflow
            assert isinstance(local_cores, int), "local_cpu_cores_for_workflow must be specified for local runs"
            cmd_args.extend(["--cores", str(local_cores) if local_cores > 1 else "1"])
        else:  # slurm
            config = self._base_builder.generate_snakemake_config(mode="slurm")
            config_dir = self._base_builder.write_snakemake_config(config, mode="slurm")
            cmd_args.extend(
                [
                    "--profile",
                    str(config_dir),
                    "--executor",
                    "slurm",
                    "--printshellcmds",
                ]
            )

        if dry_run:
            cmd_args.append("--dry-run")

        # Reprocess concurrency gate: refuse fast with a WorkflowError —
        # never input() — when a live orchestration DRIVER for this master
        # analysis exists. Default-safe when no _orchestrator/ sentinel is
        # present, and coexists with queued/running _submitted/ sim
        # WORKERS. Skipped for dry runs (planning only — nothing is
        # submitted, no zarr is written). When the FACADE already claimed
        # (claimed_driver_id, via _base_builder._acquire_reprocess_driver_claim)
        # the gate ran BEFORE the facade's destructive invalidation and the
        # self-sentinel is already on disk; re-gating here would find our OWN
        # sentinel and self-deadlock, so the claim is ADOPTED, not re-taken.
        import os

        from hhemt import orchestrator_sentinels as _osent

        driver_id = claimed_driver_id if claimed_driver_id is not None else _osent.new_driver_id()
        remove_self_sentinel = claimed_driver_id is not None and not dry_run
        if claimed_driver_id is not None:
            # Ownership transfers here — see the twin comment in
            # SnakemakeWorkflowBuilder.submit_reprocess_workflow. The claim was
            # recorded on the BASE builder, so it is cleared there.
            self._base_builder._reprocess_claim_driver_id = None
        if not dry_run and claimed_driver_id is None:
            gate_err = self._base_builder._orchestrator_liveness_gate(
                analysis_dir=analysis_dir,
                exclude_driver_id=driver_id,
            )
            if gate_err is not None:
                raise gate_err
            # Reprocess self-sentinel: write-own-then-scan-others mutual
            # exclusion vs a second reprocess. Always mode="local"/pid=os.getpid()
            # — reprocess overrides 1_job_many_srun_tasks -> batch_job but never
            # allocates its own tmux/sbatch driver, so it never produces a
            # tmux/sbatch self-sentinel. A blocking-local reprocess removes it in
            # the finally; a detached Popen reprocess leaves it (reclaimed by the
            # gate's ps -p {pid} arm once this login-node process exits).
            _osent.write_orchestrator_sentinel(
                analysis_dir,
                driver_id=driver_id,
                workflow_submission_mode="local",
                pid=os.getpid(),
            )
            remove_self_sentinel = True

        try:
            # Facade — reconciliation against analysis_dir/_status/_submitted/.
            # skip_lock_check=True bypasses the toolkit-side input() prompt; the
            # orchestrator-liveness gate above is the concurrency authority and
            # --nolock is on the subprocess. The reconciliation this call runs still
            # protects reprocess from a parallel live sim driver double-submitting.
            self._base_builder._pre_snakemake_invocation_guards(
                snakefile_path,
                dry_run=dry_run,
                verbose=verbose,
                working_dir=analysis_dir,
                skip_lock_check=True,
            )

            # Subprocess invocation. Local runs block; slurm runs detach.
            if mode == "local":
                with open(snakemake_logfile, "w") as log_f:
                    result = subprocess.run(
                        cmd_args,
                        cwd=str(analysis_dir),
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                if verbose:
                    print(f"[Snakemake] command: \n     {' '.join(cmd_args)}")
                if result.returncode != 0:
                    return {
                        "success": False,
                        "mode": "local",
                        "snakefile_path": snakefile_path,
                        "job_id": None,
                        "message": (f"Snakemake sensitivity reprocess failed. See {snakemake_logfile} for details."),
                        "snakemake_logfile": snakemake_logfile,
                    }
                if verbose:
                    print("[Snakemake] Sensitivity reprocess completed successfully", flush=True)
                self.sensitivity_analysis._update_experiment_log()
                return {
                    "success": True,
                    "mode": "local",
                    "snakefile_path": snakefile_path,
                    "job_id": None,
                    "message": "Sensitivity reprocess completed successfully",
                    "snakemake_logfile": snakemake_logfile,
                }

            # slurm path
            with open(snakemake_logfile, "w") as log_f:
                proc = subprocess.Popen(
                    cmd_args,
                    cwd=str(analysis_dir),
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            if verbose:
                print(
                    f"[Snakemake] Sensitivity reprocess submitted to background (PID: {proc.pid})",
                    flush=True,
                )
            # Detached driver: leave the self-sentinel for the gate's liveness
            # reclaim — do NOT remove it in the finally.
            remove_self_sentinel = False
            self.sensitivity_analysis._update_experiment_log()
            return {
                "success": True,
                "mode": "slurm",
                "snakefile_path": snakefile_path,
                "job_id": None,
                "message": "Sensitivity reprocess submitted to SLURM (detached)",
                "process": proc,
                "snakemake_logfile": snakemake_logfile,
            }
        finally:
            if remove_self_sentinel:
                _osent.remove_orchestrator_sentinel(analysis_dir, driver_id)
