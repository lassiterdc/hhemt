"""Bundle-side regeneration-scoped Snakefile generator.

Produces a regeneration-scoped Snakefile inside a bundle, containing
only the rules needed to re-render the analysis report locally — plot
rules + render_report + rule all. Simulation, processing, consolidation,
and sensitivity-orchestration rules are NOT emitted.

Public surface:

    generate_regeneration_snakefile(bundle_root, *, static_backend) -> str
        Return the Snakefile body as a string.

    write_regeneration_snakefile(bundle_root, *, static_backend) -> Path
        Write the Snakefile to ``{bundle_root}/Snakefile`` and return the path.
        The bundle's verbatim copy of the source-side Snakefile lives at
        ``{bundle_root}/Snakefile.source`` (preserved for debugging value
        per Plan Phase 2 D1).

Per Plan Phase 2 D3: ``static_backend`` is a required keyword-only param —
no in-code default. The cfg-level default is ``"plotly"`` per Decision 4.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import yaml

from hhemt.adapters import registry
from hhemt.adapters.base import ScenarioInput
from hhemt.report_plot_ids import LABEL_GLOBALS_BLOCK
from hhemt.workflow import (
    RuleEmissionContext,
    RuleSpec,
    _emit_plot_rule,
    _emit_render_report_rule,
    _emit_rule_all,
    _output_ext_for,
)

_RENDER_REPORT_RESOURCES_YAML = "        mem_mb=2000,\n        time_min=30,\n        cpus_per_task=1,"


def generate_regeneration_snakefile(
    bundle_root: Path,
    *,
    static_backend: Literal["matplotlib", "plotly"],
) -> str:
    """Generate the regeneration-scoped Snakefile body as a string."""
    bundle_root = bundle_root.resolve()
    cfg_analysis = yaml.safe_load((bundle_root / "cfg_analysis.yaml").read_text())
    is_sensitivity = bool(cfg_analysis.get("toggle_sensitivity_analysis", False))

    ctx = _make_rule_emission_context(
        bundle_root=bundle_root,
        is_sensitivity=is_sensitivity,
        static_backend=static_backend,
    )
    rule_specs = _harvest_rule_specs(
        bundle_root=bundle_root,
        is_sensitivity=is_sensitivity,
        cfg_analysis=cfg_analysis,
    )
    preamble = _build_preamble()
    config_block = _build_config_block(
        cfg_analysis=cfg_analysis, is_sensitivity=is_sensitivity, bundle_root=bundle_root
    )
    report_directive = 'report: "report/workflow_description.rst"\n'

    plot_output_paths = tuple(
        f'"{p}"'
        for spec in rule_specs
        for p in _expand_wildcards_to_existing_files(_resolve_output_path(spec, ctx), bundle_root)
    )
    render_report_targets = ('"analysis_report.html"', '"analysis_report.zip"')
    status_flags = _status_flags_for(is_sensitivity, cfg_analysis)

    rule_all_block = _emit_rule_all(
        status_flags=status_flags,
        plot_output_paths=plot_output_paths,
        render_report_targets=render_report_targets,
        ctx=ctx,
    )
    refused = _rule_names_declaring_omitted_zarrs(bundle_root, rule_specs)
    plot_rule_blocks = "".join(
        _refuse_rule_shell(_emit_plot_rule(spec, ctx), refused[spec.rule_name])
        if spec.rule_name in refused
        else _emit_plot_rule(spec, ctx)
        for spec in rule_specs
    )
    render_report_block = _emit_render_report_rule(
        plot_output_paths=plot_output_paths,
        ctx=ctx,
        resources_yaml=_RENDER_REPORT_RESOURCES_YAML,
    )

    return "\n".join(
        [
            preamble,
            config_block,
            report_directive,
            rule_all_block,
            plot_rule_blocks,
            render_report_block,
        ]
    )


def write_regeneration_snakefile(
    bundle_root: Path,
    *,
    static_backend: Literal["matplotlib", "plotly"],
) -> Path:
    """Generate the Snakefile and write it to ``{bundle_root}/Snakefile``.

    Overwrites any existing ``Snakefile``. The verbatim source-side copy
    lives at ``Snakefile.source`` per Plan Phase 2 D1 and is untouched.
    """
    bundle_root = bundle_root.resolve()
    text = generate_regeneration_snakefile(bundle_root, static_backend=static_backend)
    out = bundle_root / "Snakefile"
    out.write_text(text + "\n")
    return out


def _omitted_output_zarrs(bundle_root: Path) -> list[str]:
    """The stores ``emit_bundle(omit_output_zarrs=True)`` left out, read from the bundle's own
    ``bundle_manifest.json`` (``omitted_output_zarrs``). ``[]`` when the manifest is absent,
    unreadable, or lacks the key -- a default bundle, for which nothing here changes."""
    from hhemt.version_migration.constants import BUNDLE_MANIFEST_FILENAME

    manifest = bundle_root / BUNDLE_MANIFEST_FILENAME
    if not manifest.is_file():
        return []
    try:
        return list(json.loads(manifest.read_text()).get("omitted_output_zarrs", []) or [])
    except (OSError, ValueError):
        return []


def _rule_names_declaring_omitted_zarrs(bundle_root: Path, rule_specs: tuple[RuleSpec, ...]) -> dict[str, list[str]]:
    """Map each rule name whose figure family declared an omitted store IN FULL to those stores.

    A rule re-run inside a bundle that omitted a store would open it for data and read the
    array's FILL VALUE rather than raise (measured, zarr 3.1.5), drawing a figure of fill
    values without an error; the rule therefore refuses instead. A sidecar that qualifies the
    store metadata-only is not a full declarant. The match is by sidecar stem (the rule's
    ``output_path_template`` with ``__OUTPUT_EXT__`` read as ``.manifest.json``, wildcards
    globbed), so a rule is refused when ANY sidecar of its family declares an omitted store in
    full. Empty when no store was omitted, so a default bundle's Snakefile is unchanged.
    """
    import re as _re

    from hhemt.report_renderers._figure_emission import _iter_manifest_declarations

    omitted = _omitted_output_zarrs(bundle_root)
    plots_dir = bundle_root / "plots"
    if not omitted or not plots_dir.is_dir():
        return {}
    root_resolved = bundle_root.resolve()
    omitted_by_resolved = {(bundle_root / store).resolve(): store for store in omitted}
    full_declarants: dict[str, set[str]] = {}
    for stem, declared, qualified in _iter_manifest_declarations(plots_dir, bundle_root):
        for path in set(declared) - qualified:
            # A declaration outside the bundle root keeps its emit-time spelling in the sidecar
            # (``../outside/x.zarr``) while the emit carried the store as ``external/{name}``
            # (``_emit._source_rel``), so it is matched through that entry as well.
            candidates = [path]
            if not path.is_relative_to(root_resolved):
                candidates.append((root_resolved / "external" / path.name).resolve())
            for candidate in candidates:
                if candidate in omitted_by_resolved:
                    full_declarants.setdefault(stem, set()).add(omitted_by_resolved[candidate])
    out: dict[str, list[str]] = {}
    for spec in rule_specs:
        glob_pat = _re.sub(r"\{[^{}]+\}", "*", spec.output_path_template.replace("__OUTPUT_EXT__", ".manifest.json"))
        stores: set[str] = set()
        for sidecar in bundle_root.glob(glob_pat):
            stores |= full_declarants.get(sidecar.name.removesuffix(".manifest.json"), set())
        if stores:
            out[spec.rule_name] = sorted(stores)
    return out


def _refuse_rule_shell(rule_block: str, stores: list[str]) -> str:
    """Replace a plot rule's ``shell:`` body with a refusal that exits non-zero.

    The message names ``--omit-output-zarrs`` and each omitted store. It carries no ``{`` or
    ``}`` (Snakemake formats the shell string) and no single quote (it sits in single quotes).
    """
    head, sep, _tail = rule_block.partition('    shell:\n        """\n')
    assert sep, "plot rule block has no shell section to replace"
    message = (
        "REFUSED: this bundle was emitted with --omit-output-zarrs, so the store(s) "
        + ", ".join(stores)
        + " carry no chunk data and this figure would be drawn from fill values. "
        "Re-emit the bundle without --omit-output-zarrs to re-render it."
    )
    return head + sep + f"        echo '{message}' >&2\n        exit 1\n" + '        """\n'


def _bundle_arm_label(bundle_root: Path) -> str:
    """The benchmarking arm label, read from the bundle's own cfg_analysis.yaml.

    Reads the REQUIRED ``adapter_keys`` list, the analysis-level model selection since layout
    35 (ADR-3, ADR-4), so absence of the field is impossible in a bundle this toolkit emits --
    the same argued safety property the predicate evaluation below relies on. A missing
    cfg_analysis.yaml yields "", which the emitter turns into a dropped label key rather than
    an empty facet value.
    """
    from hhemt.report_renderers._model_arms import arm_label

    _ana_path = bundle_root / "cfg_analysis.yaml"
    _cfg = (yaml.safe_load(_ana_path.read_text()) if _ana_path.is_file() else {}) or {}
    return arm_label(list(_cfg.get("adapter_keys") or []))


def _make_rule_emission_context(
    *,
    bundle_root: Path,
    is_sensitivity: bool,
    static_backend: Literal["matplotlib", "plotly"],
) -> RuleEmissionContext:
    """Build a bundle-root-relative RuleEmissionContext.

    Bundle-relative config args; no conda env (consume-side does not
    invoke --use-conda).
    """
    return RuleEmissionContext(
        python_executable="python",
        log_dir_rel="_logs",
        conda_env_path="",
        model_arm=_bundle_arm_label(bundle_root),
        config_args_str=("--system-config cfg_system.yaml \\\n            --analysis-config cfg_analysis.yaml"),
        is_sensitivity=is_sensitivity,
        static_backend=static_backend,
    )


def _harvest_rule_specs(
    *,
    bundle_root: Path,
    is_sensitivity: bool,
    cfg_analysis: dict,
) -> tuple[RuleSpec, ...]:
    """Construct the RuleSpec list for the regeneration-scoped Snakefile by
    iterating the active reporting set's renderer_selection (P1b / TO-8).

    Each figure's bundle facts (rule_name, renderer_module, output path,
    report_kwargs, wildcards, resources, log) live on the registry's
    rule_spec_template tuple, so the registry is the single source the source-side
    builders' report(category=) strings are cross-checked against
    (tests/test_reporting_set_cosourcing.py). Adding a set or renderer is a
    registry edit; this harvest carries no per-renderer branch. The harvest still
    owns the two runtime-only facts: source_paths (read from a plot manifest
    sidecar for non-wildcarded figures; () for wildcarded figures, whose concrete
    paths are glob-expanded downstream) and input_flags=() (regeneration-scoped --
    the bundle carries no _status/*.flag inputs).

    The active set NAME is read from cfg_analysis["report"]["reporting_set"] and
    resolved through config.report.resolve_reporting_set_names -- the shared
    sentinel-plus-validation helper that config.report's own config-object
    resolver wraps. The value may be one name or a LIST of names, and a bundle's
    cfg_analysis.yaml is dumped from the VALIDATED model, so this site receives a
    list even when the source config was written with a bare string. A
    non-"default" name is taken verbatim (so a "dem_resolution" bundle regenerates
    the DEM set); the "default" sentinel and an absent or empty field resolve to
    "benchmarking" when is_sensitivity else the standard set; an unknown name
    raises a field-named ConfigurationError.
    """
    from hhemt.config.report import resolve_reporting_set_names
    from hhemt.report_renderers._reporting_sets import (
        compose_reporting_sets,
        renderer_active,
    )

    # Read the active reporting-set selection from config rather than hardcoding
    # the default→benchmarking/default resolution: a bundle whose source run
    # selected a non-default set (e.g. "compute_sensitivity") must regenerate the
    # SAME renderer set the source side emitted, or the bundle Snakefile diverges
    # from the source Snakefile. Resolution DELEGATES to
    # config.report.resolve_reporting_set_names -- the single implementation the
    # config-object resolver also wraps -- rather than reimplementing the sentinel
    # rule here. Delegating is what keeps the bundle path's VALIDATION: the helper
    # raises a field-named ConfigurationError on an unknown set, whereas a
    # hand-inlined sentinel followed by the bare get_reporting_set accessor
    # surfaces a typo'd reporting_set as an opaque KeyError.
    _report = (cfg_analysis or {}).get("report") or {}
    active_set = compose_reporting_sets(
        resolve_reporting_set_names(
            _report.get("reporting_set"),
            is_sensitivity=is_sensitivity,
        )
    )
    # Phase 3: per-plot disable. Filtering the harvest's renderer_selection drops
    # the renderer's RuleSpec(s), which in turn drops its plot_output_paths from
    # BOTH rule all and render_report (both derive from rule_specs in
    # generate_regeneration_snakefile), so the bundle stays in emission/enumeration
    # lockstep in one place.
    _disabled = _report.get("disabled_renderers") or []

    # Predicate gates, BOTH fields. The registry declares predicate_key at two levels —
    # RendererSelection.predicate_key (whole selection) and RuleSpecTemplate.predicate_key
    # (one figure within a selection) — and the SOURCE-side dispatcher honours both.
    # Without the same gates here the bundle Snakefile carries rules its own source
    # Snakefile never had, and those figure families then glob-expand to nothing.
    #
    # ONLY a predicate whose backing field CANNOT be absent may be evaluated. That is the
    # whole rule, and it admits exactly one key today: has_swmm_link_outputs reads the
    # analysis's adapter list (``adapter_keys``), which is REQUIRED, so absence is impossible.
    #
    # Every other predicate reads an OPTIONAL cfg_analysis key — eda.enabled_plots,
    # clear_raw, independent_vars, n_members — and for those, absence is
    # indistinguishable from false. Reading an absent field as false converts a missing
    # RECORD into a positive gating DECISION, which silently drops a figure family that is
    # present on disk. Measured: the checked-in sensitivity_master fixture carries no `eda`
    # block, so evaluating has_eda_artifact gates out the EDA selection and reintroduces
    # the exact silent omission tests/test_bundle_snakefile_generator.py already guards.
    # Unlisted keys therefore fail OPEN via the .get(..., True) default below, and the
    # on-disk glob plus _expand_wildcards_to_existing_files' omission handles those
    # families instead.
    #
    # has_swmm_link_outputs asks the DESCRIPTORS which listed adapters accept the SWMM
    # network (DR-4), so this generator names no adapter key and the answer follows the
    # registry when a fourth adapter lands.
    _ana_path = bundle_root / "cfg_analysis.yaml"
    _cfg_analysis = yaml.safe_load(_ana_path.read_text()) if _ana_path.is_file() else {}
    _listed_keys = (_cfg_analysis or {}).get("adapter_keys") or []
    _predicate_inputs = {
        "has_swmm_link_outputs": any(
            ScenarioInput.SWMM_NETWORK.value in registry.descriptor(key).accepted_scenario_inputs
            for key in _listed_keys
            if registry.is_registered(key)
        ),
    }

    def _predicate_passes(key: str | None) -> bool:
        """True when `key` is absent, unlisted (fail-open), or evaluates True."""
        return key is None or bool(_predicate_inputs.get(key, True))

    specs: list[RuleSpec] = []
    for sel in active_set.renderer_selection:
        if not renderer_active(sel.builder_key, _disabled):
            continue
        if not _predicate_passes(sel.predicate_key):
            continue
        for tmpl in sel.rule_spec_template:
            if not _predicate_passes(tmpl.predicate_key):
                continue
            specs.append(
                RuleSpec(
                    rule_name=tmpl.rule_name,
                    renderer_module=tmpl.renderer_module,
                    input_flags=(),  # bundle-side regen-only: no status flag input
                    output_path_template=tmpl.output_path_template,
                    source_paths=(),
                    sources_from_manifest=True,
                    wildcards=tmpl.wildcards,
                    extra_cli_flags=(),
                    extra_params=(),
                    report_kwargs=dict(tmpl.report_kwargs),
                    resources_yaml=tmpl.resources_yaml,
                    log_path_template=tmpl.log_path_template,
                )
            )
    return tuple(specs)


def _load_source_paths(sidecar_path: Path) -> list[str]:
    """Read source_paths_relative from a plot manifest sidecar.

    Returns the bare relative-path list (lossy form); ``format_sources_rst``
    accepts ``list[str]`` and degrades gracefully (no variable sub-bullets).
    """
    if not sidecar_path.exists():
        return []
    data = json.loads(sidecar_path.read_text())
    return list(data.get("source_paths_relative", []))


def _build_preamble() -> str:
    """Emit the import preamble + _toolkit_version block (mirror of
    source-side workflow.py preamble).
    """
    return (
        "# Auto-generated by Bundle.regenerate_report\n"
        "\n"
        "import os\n"
        "import glob\n"
        "from datetime import datetime as _dt\n"
        "from hhemt.report_renderers._figure_emission import "
        "format_sources_rst as _fmt_sources_rst\n"
        "\n"
        "try:\n"
        "    from importlib.metadata import version as _pkg_version\n"
        '    _toolkit_version = _pkg_version("hhemt")\n'
        "except Exception:\n"
        '    _toolkit_version = "unknown"\n' + LABEL_GLOBALS_BLOCK
    )


def _counts_from_scenario_status(bundle_root: Path) -> tuple[int | None, int | None]:
    """(scenarios, members) counted from the bundled ``scenario_status.csv``; ``None`` where unknown.

    A scenario is one event in one analysis or member, so scenarios are the distinct
    (member, event) pairs of the file and members are its distinct member ids. The
    analysis configuration carries neither count, so a bundle without the file has no
    source for them and the front page omits them.
    """
    import pandas as pd

    from hhemt.member_identity import resolve_member_id_column

    csv = bundle_root / "scenario_status.csv"
    if not csv.is_file():
        return None, None
    try:
        df = pd.read_csv(csv)
    except (OSError, ValueError):
        return None, None
    if "event_iloc" not in df.columns:
        return None, None
    member_col = resolve_member_id_column(df.columns)
    keys = [member_col, "event_iloc"] if member_col else ["event_iloc"]
    n_scenarios = int(len(df[keys].drop_duplicates()))
    n_members = int(df[member_col].nunique()) if member_col else None
    return n_scenarios, n_members


def _build_config_block(*, cfg_analysis: dict, is_sensitivity: bool, bundle_root: Path | None = None) -> str:
    """Emit the config[...] assignment block matching the source-side form.

    Counts come from the bundled ``scenario_status.csv``; a count with no source is
    assigned ``None`` and the front page template omits it.
    """
    n_sims, n_members = _counts_from_scenario_status(bundle_root) if bundle_root is not None else (None, None)
    analysis_id = cfg_analysis.get("analysis_id", "unknown")
    lines = [
        "# Config dict consumed by report_templates/workflow_description.rst.j2",
        f'config["analysis_id"] = {analysis_id!r}',
        'config["toolkit_version"] = _toolkit_version',
        f'config["n_sims"] = {n_sims!r}',
        f'config["is_sensitivity"] = {is_sensitivity}',
        'config["report"] = {"generated_at": _dt.now().isoformat(timespec="seconds")}',
    ]
    if is_sensitivity:
        independent_vars = ((cfg_analysis.get("report") or {}).get("sensitivity") or {}).get("independent_vars") or []
        lines.append(f'config["n_members"] = {n_members!r}')
        lines.append(f'config["independent_vars"] = {list(independent_vars)!r}')
        group_by = ((cfg_analysis.get("report") or {}).get("sensitivity") or {}).get("group_by_var")
        if group_by:
            lines.append(f'config["group_by_var"] = {group_by!r}')
    return "\n".join(lines) + "\n"


def _resolve_output_path(spec: RuleSpec, ctx: RuleEmissionContext) -> str:
    """Substitute __OUTPUT_EXT__ in the spec's output_path_template."""
    ext = _output_ext_for(ctx.static_backend, spec.renderer_module)
    return spec.output_path_template.replace("__OUTPUT_EXT__", ext)


def _expand_wildcards_to_existing_files(template: str, bundle_root: Path) -> tuple[str, ...]:
    """Glob-expand Snakemake wildcards in a path template against the
    bundle filesystem.

    rule_all and render_report inputs cannot be wildcarded (Snakemake
    needs concrete file paths to materialize the DAG). The
    regeneration-scoped Snakefile lists each existing plot file
    explicitly.

    Discovery strategy: substitute wildcards with ``*`` and glob first
    against the plot artifact itself; if no matches, fall back to
    globbing against the corresponding ``.manifest.json`` sidecar
    (since bundle fixtures may carry only the manifest sidecars, not
    the rendered plot files). Each wildcard match yields one expanded
    path. If neither matches, return ``()`` — the family is OMITTED from
    rule_all and render_report. Returning the template verbatim is NOT an
    option: it is wildcarded, which the first paragraph rules out, and the
    emitted Snakefile then fails to parse (measured: WildcardError in rule
    all on a pure-TRITON bundle whose conduit family has no files).
    """
    import re as _re

    glob_pat = _re.sub(r"\{[^{}]+\}", "*", template)
    if glob_pat == template:
        return (template,)
    matches = sorted(str(p.relative_to(bundle_root)) for p in bundle_root.glob(glob_pat))
    if matches:
        return tuple(matches)
    # Fallback: glob for the manifest sidecar; the plot path is the manifest
    # stem with the originally-templated extension.
    ext_match = _re.search(r"\.[^./{}]+$", template)
    if not ext_match:
        # Same omission rule as the sidecar miss below: a wildcarded template can never be
        # returned to rule_all / render_report. Unreachable today (every registry
        # output_path_template carries __OUTPUT_EXT__, which _resolve_output_path
        # substitutes before this call), but repaired so the class cannot re-open when a
        # template is added without the token.
        return ()
    ext = ext_match.group(0)
    manifest_glob = glob_pat[: -len(ext)] + ".manifest.json"
    sidecars = sorted(bundle_root.glob(manifest_glob))
    if not sidecars:
        # OMIT, never return the wildcarded template: rule_all and render_report cannot
        # carry wildcards (see this function's own contract above), so returning it emits
        # an unparseable Snakefile — measured as WildcardError in rule all on a
        # pure-TRITON bundle. With the harvest's predicate gate in place, a family that
        # reaches here is UNEXPECTEDLY absent (its predicate passed, or it has none, yet
        # no file and no sidecar exists) — the failed-render state, not the empty-by-
        # design one. Warn rather than omit silently: this runs in-process from
        # Bundle.regenerate_report, not inside a rule shell, so the warning is seen.
        import warnings as _warnings

        _warnings.warn(
            f"Bundle regeneration: no files and no manifest sidecars matched "
            f"{glob_pat!r}; this figure family is omitted from rule all and "
            f"render_report. If the family was expected, its figures failed to render "
            f"or were deleted.",
            stacklevel=2,
        )
        return ()
    return tuple(str(s.relative_to(bundle_root)).removesuffix(".manifest.json") + ext for s in sidecars)


def _status_flags_for(is_sensitivity: bool, cfg_analysis: dict) -> tuple[str, ...]:
    """Consume-side regen-only: returns empty tuple.

    The source-side rule_all references _status/*.flag inputs from
    simulation/processing/consolidation rules. The regen Snakefile emits
    no such rules and the bundle does not carry the flag files, so
    including them in consume-side rule_all would trigger
    MissingInputException at parse time. The render_report rule consumes
    plot outputs directly.
    """
    return ()
