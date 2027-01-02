"""Preflight validation for TRITON-SWMM configurations.

This module provides comprehensive validation of system and analysis configurations
before launching expensive simulation work. Validation catches configuration errors
early, provides actionable error messages, and accumulates all issues for fix-all-at-once UX.

Architecture:
- ValidationResult: Dataclass holding errors, warnings, and validation status
- ValidationIssue: Individual validation failure with field, message, and fix hint
- validate_system_config(): System configuration validators
- validate_analysis_config(): Analysis configuration validators
- preflight_validate(): Entry point for full validation

Integration Points:
- TRITONSWMM_analysis.validate(): Explicit validation method
- CLI entry points (future): Call preflight_validate() before orchestration
- optionally in __init__ with skip_validation flag (future)

Ref: docs/planning/refactors/frontend_validation_checklist.md
"""

import csv
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from hhemt.adapters import registry
from hhemt.adapters.base import EXTERNAL_BOUNDARY_KINDS
from hhemt.adapters.license import configured_stages, license_refusals, provision_routes
from hhemt.config.analysis import adapter_listed, analysis_config, effective_open_boundaries, enabled_keys
from hhemt.config.system import system_config
from hhemt.exceptions import ConfigurationError
from hhemt.sif.identity import verify_solver_image
from hhemt.swmm_runnable import SECTION_ROLE_TABLE, SWMM_ROLES
from hhemt.triton_cfg import SOLVER_OPTIONS, departs_from_default


class IssueLevel(Enum):
    """Validation issue severity levels."""

    ERROR = "error"  # Must be fixed before execution
    WARNING = "warning"  # Allowed but should be reviewed


@dataclass
class ValidationIssue:
    """A single validation failure or warning.

    Attributes:
        level: ERROR or WARNING
        field: Configuration field path (e.g., "system.toggle_use_constant_mannings")
        message: What went wrong
        current_value: Current field value (optional)
        fix_hint: How to fix the issue (actionable guidance)
        config_line: The YAML to paste into the configuration to fix the issue (optional), rendered last as ``Write:``
        layer_edit: A fix that edits a boundary layer rather than a configuration (optional), rendered last as
            ``Edit:``
    """

    level: IssueLevel
    field: str
    message: str
    current_value: Any | None = None
    fix_hint: str | None = None
    config_line: str | None = None
    layer_edit: str | None = None

    def __str__(self) -> str:
        """Format issue for display."""
        lines = [
            f"[{self.level.value.upper()}] {self.field}",
            f"  Problem: {self.message}",
        ]
        if self.current_value is not None:
            lines.append(f"  Current value: {self.current_value}")
        if self.fix_hint:
            lines.append(f"  Fix: {self.fix_hint}")
        if self.config_line:
            lines.append("  Write:")
            lines.extend(f"    {line}" for line in self.config_line.splitlines())
        if self.layer_edit:
            lines.append(f"  Edit: {self.layer_edit}")
        return "\n".join(lines)


@dataclass
class ValidationResult:
    """Result of preflight validation.

    Attributes:
        errors: List of ERROR-level issues (must be fixed)
        warnings: List of WARNING-level issues (review recommended)
        context: Optional validation context (e.g., "system_config", "analysis_config")
    """

    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)
    context: str | None = None

    @property
    def is_valid(self) -> bool:
        """True if no errors (warnings allowed)."""
        return len(self.errors) == 0

    @property
    def has_warnings(self) -> bool:
        """True if any warnings present."""
        return len(self.warnings) > 0

    @property
    def issue_count(self) -> int:
        """Total number of issues (errors + warnings)."""
        return len(self.errors) + len(self.warnings)

    def add_error(
        self,
        field: str,
        message: str,
        current_value: Any | None = None,
        fix_hint: str | None = None,
        config_line: str | None = None,
        layer_edit: str | None = None,
    ):
        """Add an error-level issue."""
        self.errors.append(
            ValidationIssue(
                level=IssueLevel.ERROR,
                field=field,
                message=message,
                current_value=current_value,
                fix_hint=fix_hint,
                config_line=config_line,
                layer_edit=layer_edit,
            )
        )

    def add_warning(
        self,
        field: str,
        message: str,
        current_value: Any | None = None,
        fix_hint: str | None = None,
        config_line: str | None = None,
        layer_edit: str | None = None,
    ):
        """Add a warning-level issue."""
        self.warnings.append(
            ValidationIssue(
                level=IssueLevel.WARNING,
                field=field,
                message=message,
                current_value=current_value,
                fix_hint=fix_hint,
                config_line=config_line,
                layer_edit=layer_edit,
            )
        )

    def merge(self, other: "ValidationResult"):
        """Merge another ValidationResult into this one."""
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)

    def raise_if_invalid(self):
        """Raise ConfigurationError if validation failed (has errors).

        Raises:
            ConfigurationError: If any ERROR-level issues present
        """
        if not self.is_valid:
            error_summary = f"{len(self.errors)} configuration error(s)"
            if self.context:
                error_summary += f" in {self.context}"

            lines = [error_summary + ":"]
            for i, err in enumerate(self.errors, 1):
                lines.append(f"\n{i}. {err}")

            raise ConfigurationError(
                field="validation",
                message="\n".join(lines),
            )

    def __str__(self) -> str:
        """Format validation result for display."""
        if self.is_valid and not self.has_warnings:
            return "✓ Validation passed"

        lines = []
        if self.errors:
            lines.append(f"✗ {len(self.errors)} ERROR(S):")
            for i, err in enumerate(self.errors, 1):
                lines.append(f"\n{i}. {err}\n")

        if self.warnings:
            lines.append(f"⚠ {len(self.warnings)} WARNING(S):")
            for i, warn in enumerate(self.warnings, 1):
                lines.append(f"\n{i}. {warn}\n")

        return "\n".join(lines)


# ============================================================================
# System Config Validators
# ============================================================================


def validate_system_config(cfg: system_config) -> ValidationResult:
    """Validate system configuration.

    Checks:
    - Core path existence
    - Toggle dependencies (manning's, hydrology, SWMM)
    - Toggle exclusions (forbid incompatible inputs)
    - Model selection sanity (at least one model enabled)

    Args:
        cfg: System configuration to validate

    Returns:
        ValidationResult with errors and warnings
    """
    result = ValidationResult(context="system_config")

    # Core path checks (section 3: Core path checks)
    _validate_system_paths(cfg, result)
    _warn_output_dir_parent_absent(cfg, result)

    # Toggle dependency checks (section 3: Toggle dependency checks)
    _validate_toggle_dependencies_system(cfg, result)

    # Toggle exclusion checks (section 3: Toggle exclusion checks)
    _validate_toggle_exclusions_system(cfg, result)

    # The observation-point file's own format (whether each point lies on the DEM waits for scenario preparation)
    _validate_observation_points_file(cfg, result)

    return result


def _validate_system_paths(cfg: system_config, result: ValidationResult):
    """Validate required system config paths exist."""
    required_paths = {
        "system_directory": cfg.system_directory,
        "watershed_gis_polygon": cfg.watershed_gis_polygon,
        # the surface sources' own files are judged below, one per stanza entry
        "SWMM_model": cfg.SWMM_model,
        "TRITONSWMM_software_directory": cfg.TRITONSWMM_software_directory,
    }

    for field_name, path_val in required_paths.items():
        # Exempt toolkit-owned OUTPUT path fields (json_schema_extra
        # {"toolkit_owned_output": True} -- e.g. TRITONSWMM_software_directory,
        # SWMM_software_directory). The clone/build gate CREATES these at
        # run/setup, so they legitimately do not exist at config-load time and
        # may be None in a reconstituted reprex bundle's synthesized
        # system_config (bundle-reprex-roundtrip Phase 1). Mirrors
        # config/base.py::_check_paths_exist.
        field_info = system_config.model_fields.get(field_name)
        extra = field_info.json_schema_extra if field_info is not None else None
        if isinstance(extra, dict) and extra.get("toolkit_owned_output"):
            continue
        if path_val is None:
            result.add_error(
                field=f"system.{field_name}",
                message=f"Required path for {field_name} is None",
                current_value=None,
                fix_hint=f"Set {field_name} in system config YAML",
            )
        elif not Path(path_val).exists():
            result.add_error(
                field=f"system.{field_name}",
                message=f"Path does not exist for {field_name}: {path_val}",
                current_value=str(path_val),
                fix_hint="Create the file/directory or correct the path in system config",
            )

    stanza = getattr(cfg, "surface_preparation", None)
    sources = list(stanza.sources) if stanza is not None else []
    listed_sources = len(sources)
    if stanza is not None and stanza.footprints is not None:
        sources.append(stanza.footprints)
    for index, entry in enumerate(sources):
        if entry.path is not None and not Path(entry.path).exists():
            label = (
                f"surface_preparation.sources[{index}].path"
                if index < listed_sources
                else ("surface_preparation.footprints.path")
            )
            result.add_error(
                field=f"system.{label}",
                message=f"Path does not exist for {label}: {entry.path}",
                current_value=str(entry.path),
                fix_hint="Create the file or correct the path in system config",
            )


def assert_both_configs_load(system_yaml: Path, analysis_yaml: Path) -> None:
    """Load BOTH config documents and report every failure from both, together.

    The loader validates one model at a time and raises on the first, so a user with
    errors in both configs fixes one set, re-runs, and only then learns about the other.
    `docs/how-to/config-filling.md` promises the opposite. This runs both loads, collects
    both schema failures, and raises ONE `ConfigurationError` carrying both. A schema
    failure reaches this loop as a `ConfigurationError` (the loader converts pydantic's
    `ValidationError` and names the file); a missing file (`FileNotFoundError`) or an
    empty one (`ValueError`) is not a schema failure and propagates unchanged.

    Purely additive: on the all-clear path it returns None and the caller constructs as
    before. The double read of two small YAMLs is deliberate -- it keeps this helper from
    having to hand its parsed models to two constructors with different signatures.
    """
    from hhemt.config.loaders import load_analysis_config, load_system_config

    problems: list[str] = []
    for label, path, loader in (
        ("system", system_yaml, load_system_config),
        ("analysis", analysis_yaml, load_analysis_config),
    ):
        try:
            loader(Path(path))
        except ConfigurationError as exc:
            problems.append(f"{label} config ({path}):\n{exc}")
    if problems:
        raise ConfigurationError(
            field="config",
            message=(
                "Configuration validation failed. Every problem found in BOTH configs is "
                "listed below so one round of edits clears them:\n\n" + "\n\n".join(problems)
            ),
        )


def _warn_output_dir_parent_absent(cfg: system_config, result: ValidationResult):
    """WARN when `system_directory`'s parent does not exist.

    `system_directory` carries `toolkit_owned_output`, so both `_validate_system_paths`
    and `cfgBaseModel._check_paths_exist` skip it entirely -- the skip precedes both
    arms. That is CORRECT: the directory legitimately does not exist yet. The residue is
    that a misspelt path is then created rather than noticed.

    A WARNING and not an error, deliberately. Every creating site uses
    `mkdir(parents=True, exist_ok=True)`, so an absent parent is a working configuration
    -- a first run under a fresh `/scratch/{user}/{campaign}/` root has one. This is a
    typo SIGNAL, not a validity claim, and an error here would refuse legitimate configs.

    SCOPED TO `system_directory` ONLY. `analysis_dir` carries the identical residue and
    is deliberately NOT covered here: reading it would couple this system-side validator
    to the analysis config's OBJECT, and a SimpleNamespace stub that legitimately omits
    the attribute already reaches this call path. Tracked as a follow-up.
    """
    parent = Path(cfg.system_directory).expanduser().parent
    if not parent.exists():
        result.add_warning(
            field="system.system_directory",
            message=f"Parent of system_directory does not exist and will be created: {parent}",
            current_value=str(cfg.system_directory),
            fix_hint="If this is a fresh campaign root the run will create it. If it is a "
            "typo, correct system_directory now rather than after a tree is created.",
        )


def _validate_toggle_dependencies_system(cfg: system_config, result: ValidationResult):
    """Validate toggle dependencies in system config."""
    # Manning's selection dependency
    if cfg.toggle_use_constant_mannings:
        if cfg.constant_mannings is None:
            result.add_error(
                field="system.constant_mannings",
                message="Required when toggle_use_constant_mannings=True",
                current_value=None,
                fix_hint="Set constant_mannings value (e.g., 0.035) or set toggle_use_constant_mannings=False",
            )
    else:
        # Landuse-derived manning's requires lookup file
        if cfg.landuse_lookup_file is None:
            result.add_error(
                field="system.landuse_lookup_file",
                message="Required when toggle_use_constant_mannings=False",
                current_value=None,
                fix_hint="Set landuse_lookup_file path or set toggle_use_constant_mannings=True",
            )

    # Hydrology dependency
    if cfg.toggle_use_swmm_for_hydrology:
        if cfg.subcatchment_raingage_mapping is None:
            result.add_error(
                field="system.subcatchment_raingage_mapping",
                message="Required when toggle_use_swmm_for_hydrology=True",
                current_value=None,
                fix_hint="Set subcatchment_raingage_mapping path",
            )

    # The SWMM model the three roles derive from: no placeholders, listed outfalls usable, gauges mapped.
    from hhemt.swmm_utils import swmm_model_problems

    for _field, _message, _fix_hint in swmm_model_problems(cfg):
        result.add_error(field=_field, message=_message, current_value=str(cfg.SWMM_model), fix_hint=_fix_hint)


def _validate_observation_points_file(cfg: system_config, result: ValidationResult):
    """Refuse an observation-point file that is not an ``id,x,y`` CSV of unique ids and finite coordinates."""
    from hhemt.triton_cfg import observation_point_problems

    for _field, _message, _fix_hint in observation_point_problems(cfg):
        result.add_error(field=_field, message=_message, current_value=str(cfg.observation_points), fix_hint=_fix_hint)


def _validate_swmm_threads(cfg_system: system_config, cfg_analysis: analysis_config, result: ValidationResult):
    """V24 and V25: an explicit SWMM thread count fits the run mode's OpenMP count and the base model's link count.

    Applies to ``swmm_threads`` (the coupled SWMM) and to an EXPLICIT ``swmm_standalone_threads`` (the standalone
    SWMM; unset means the run mode's OpenMP count, which neither rule can refuse). V24 refuses a count above
    ``omp_thread_count(cfg_analysis)``, because SWMM never runs more threads than the OpenMP count the run mode sets.
    V25 refuses a count above 1 when the base model's links are fewer than ``4 * count``, because SWMM falls back to
    one thread below four links per thread (``project.c``). With the default of 1 neither fires.
    """
    from hhemt.run_simulation import omp_thread_count

    available = omp_thread_count(cfg_analysis)
    n_links: int | None = None
    for knob in ("swmm_threads", "swmm_standalone_threads"):
        threads = getattr(cfg_analysis, knob)
        if threads is None or threads <= 1:
            continue
        if threads > available:
            result.add_error(
                field=f"analysis.{knob}",
                message=(
                    f"{knob}={threads} exceeds the {available} OpenMP thread(s) run_mode={cfg_analysis.run_mode!r} "
                    "gives a run, and SWMM never uses more threads than that"
                ),
                current_value=threads,
                fix_hint=(
                    f"Lower {knob} to at most {available}, or use run_mode openmp, hybrid or gpu with "
                    f"n_omp_threads >= {threads}"
                ),
                config_line=f"{knob}: {available}",
            )
        swmm_model = getattr(cfg_system, "SWMM_model", None)
        if swmm_model is None or not Path(swmm_model).exists():
            continue
        if n_links is None:
            from hhemt.swmm_runnable import link_count
            from hhemt.swmm_utils import _read_model_text

            n_links = link_count(_read_model_text(Path(swmm_model)))
        if n_links < 4 * threads:
            result.add_error(
                field=f"analysis.{knob}",
                message=(
                    f"{knob}={threads} needs at least {4 * threads} links in SWMM_model and it has {n_links}; "
                    "SWMM runs one thread when a model has fewer than four links per thread"
                ),
                current_value=threads,
                fix_hint=f"Set {knob} to 1, or to at most the model's link count divided by 4",
                config_line=f"{knob}: 1",
            )


def _validate_observation_interval(cfg_system: system_config, cfg_analysis: analysis_config, result: ValidationResult):
    """Refuse an observation interval when the system lists no observation points.

    The two live in different configs (the points belong to the system, the cadence to the analysis), so only the
    pair can be judged. TRITON would write nothing for an interval alone, and silently ignoring it would let a
    user believe a series was being recorded.
    """
    # getattr: stand-in configs of existing tests predate these fields, and the real models always carry them.
    interval = getattr(cfg_analysis, "TRITON_observation_interval_s", None)
    if interval is not None and getattr(cfg_system, "observation_points", None) is None:
        result.add_error(
            field="analysis.TRITON_observation_interval_s",
            message="Set without observation_points on the system config, so TRITON records no observation series",
            current_value=interval,
            fix_hint="Set observation_points in the system config, or unset TRITON_observation_interval_s",
        )


def _validate_timeseries_discard_observation_points(
    cfg_system: system_config, cfg_analysis: analysis_config, result: ValidationResult
):
    """Refuse the series discard election together with observation points.

    With ``toggle_consolidate_timeseries`` off, ``clear_raw`` covering every enabled model and
    ``remove_after_processing`` a list naming ``timeseries``, the process runner deletes the per-scenario series
    stores. The observation groups of the consolidation are unconditional and read the per-scenario gridded store,
    and no step clears it afterwards, so the two cannot both hold: the discard would remove what the observation
    groups read, or the run would leave a series artifact against the election. The predicate is the runner's own
    (``process_simulation.timeseries_discard_arm``), so the refusal and the deletion cannot drift. The points belong
    to the system config and the election to the analysis, so only the pair can be judged.
    """
    from hhemt.process_simulation import timeseries_discard_arm

    if getattr(cfg_system, "observation_points", None) is None:
        return
    enabled = list(enabled_keys(cfg_analysis))
    if timeseries_discard_arm(cfg_analysis, enabled):
        result.add_error(
            field="analysis.remove_after_processing",
            message=(
                "observation_points (system config) is set together with toggle_consolidate_timeseries=False, "
                "clear_raw covering every enabled model and a remove_after_processing list that names timeseries: "
                "the series discard would delete the per-scenario gridded store the observation groups read, and "
                "no step clears that store afterwards"
            ),
            current_value=getattr(cfg_analysis, "remove_after_processing", None),
            fix_hint=(
                "Set toggle_consolidate_timeseries=True, or drop timeseries from remove_after_processing, "
                "or unset observation_points in the system config"
            ),
        )


def _validate_toggle_exclusions_system(cfg: system_config, result: ValidationResult):
    """Validate toggle exclusions (forbid incompatible inputs) in system config."""
    # If constant manning's enabled, landuse fields should not be set
    if cfg.toggle_use_constant_mannings:
        if cfg.landuse_lookup_file is not None:
            result.add_warning(
                field="system.landuse_lookup_file",
                message="Landuse-derived manning's inputs are ignored when constant mannings is enabled",
                current_value=str(cfg.landuse_lookup_file),
                fix_hint="Remove landuse_lookup_file or set toggle_use_constant_mannings=False",
            )


def _validate_model_selection(cfg: analysis_config, result: ValidationResult):
    """Validate that the analysis lists at least one adapter, and only registered ones (ADR-4).

    The selection moved off the system config at layout 35, so this check moved with it: an
    empty list would run no model over any scenario and prepare every scenario for nothing.

    A key the registry does not know is refused HERE, first of every check that resolves a key
    into a descriptor or a tree family (``registry.family_for`` in ``_validate_timeseries_keep``
    is one): those raise on an unregistered key, and the user would meet that raise rather than
    a refusal naming their list. ``is_registered`` is pure table lookup, so the message is
    produced without importing an adapter module.
    """
    # A stand-in config that states no list predates the field and is not judged; a config that
    # states an EMPTY list is refused, because such a run prepares every scenario for nothing.
    if getattr(cfg, "adapter_keys", None) is None:
        return
    listed = list(enabled_keys(cfg))
    if not listed:
        result.add_error(
            field="analysis.adapter_keys",
            message="At least one adapter must be listed",
            current_value=listed,
            fix_hint="List at least one adapter key in adapter_keys",
        )
        return
    unregistered = [key for key in listed if not registry.is_registered(key)]
    if unregistered:
        registered = ", ".join(registry.keys()) or "none"
        result.add_error(
            field="analysis.adapter_keys",
            message=(
                f"adapter_keys lists {', '.join(repr(key) for key in unregistered)}, which names no registered "
                f"adapter. The registered keys are: {registered}."
            ),
            current_value=listed,
            fix_hint=(
                "List only registered adapter keys, or import the module that registers the key "
                "(a test double is registered by the module HHEMT_TEST_ADAPTER_MODULES names)"
            ),
        )


#: The scenario input each ``ScenarioInput`` member is carried by, as the system-config fields
#: that produce it. The run-capability check reads this table rather than restating the inputs.
_SCENARIO_INPUT_SOURCES: dict[str, tuple[str, ...]] = {
    "swmm_network": ("SWMM_model",),
    "surface_products": ("surface_preparation", "watershed_gis_polygon"),
}


def _scenario_inputs_present(cfg_system: Any) -> frozenset[str]:
    """The prepared scenario inputs ``cfg_system`` gives every scenario of its analysis.

    The scenario set is the analysis's weather-events table, so every scenario carries the
    same system-level inputs: the SWMM network the three roles derive from, and the surface
    products a surface solver reads. An input is present when each field that produces it
    names a path that exists.
    """
    present: set[str] = set()
    for scenario_input, fields in _SCENARIO_INPUT_SOURCES.items():
        paths = [path for field in fields for path in _scenario_input_paths(cfg_system, field)]
        if paths and all(isinstance(path, Path) and path.is_file() for path in paths):
            present.add(scenario_input)
    return frozenset(present)


def _scenario_input_paths(cfg_system: Any, field: str) -> list[Any]:
    """The path(s) a scenario-input field names: the stanza's local source files for ``surface_preparation``.

    A descriptor-keyed source names no file until it is fetched, at the entry of the run, so it adds none here.
    """
    if field == "surface_preparation":
        stanza = getattr(cfg_system, field, None)
        return [entry.path for entry in stanza.sources if entry.path is not None] if stanza is not None else [None]
    return [getattr(cfg_system, field, None)]


def _surface_source_files_exist(cfg_system: Any) -> bool:
    """Whether every surface source is a local file that exists, so a raster read can be attempted now."""
    return all(
        entry.path is not None and Path(entry.path).is_file() for entry in cfg_system.surface_preparation.sources
    )


def _validate_run_capability(cfg_system: Any, cfg_analysis: analysis_config, result: ValidationResult) -> None:
    """Refuse a scenario a listed adapter's descriptor does not accept (ADR-4, DR-12).

    Every listed adapter runs every scenario, so an adapter that reads an input the scenario
    set does not carry can never complete its run: preflight refuses it here, naming the
    adapter, the input and the system field that produces it, instead of letting the run fail
    after the scenario has been prepared. An unregistered key is skipped -- the list-level
    refusal in ``_validate_model_selection`` names it and this check cannot resolve it.
    """

    # A stand-in config that states none of the scenario-input fields predates the run set and is
    # not judged: preflight is also called with partial configs, and a refusal there would report
    # a file the config never named.
    stated_fields = [field for fields in _SCENARIO_INPUT_SOURCES.values() for field in fields]
    if all(getattr(cfg_system, field, None) is None for field in stated_fields):
        return

    present = _scenario_inputs_present(cfg_system)
    missing = frozenset(_SCENARIO_INPUT_SOURCES) - present
    if not missing:
        return
    for key, descriptor in _licensed_adapter_descriptors(cfg_analysis):
        unsupported = sorted(set(descriptor.accepted_scenario_inputs) & missing)
        for scenario_input in unsupported:
            sources = ", ".join(f"system.{field}" for field in _SCENARIO_INPUT_SOURCES[scenario_input])
            result.add_error(
                field=f"analysis.adapter_keys[{key}]",
                message=(
                    f"adapter {key!r} reads the {scenario_input} scenario input, which the scenario set does "
                    f"not carry: {sources} names no existing file, so no scenario of this analysis can be "
                    f"prepared for it. The scenario inputs present are: "
                    f"{', '.join(sorted(present)) or 'none'}."
                ),
                current_value=list(cfg_analysis.adapter_keys or ()),
                fix_hint=(f"Point {sources} at the prepared input, or drop {key!r} from adapter_keys"),
            )


def _stated_adapter_keys(cell: Any) -> list[str] | None:
    """The adapter list a sensitivity cell states, or ``None`` when the cell states none.

    A cell is written as a config value, so a list arrives as itself from an ``.xlsx`` row and
    as its text form from a CSV: ``"['triton', 'swmm']"`` and ``"triton; swmm"`` both read as
    the two keys. An unparseable cell returns ``None`` and is judged a change, because the
    member it builds would carry a different list whatever the text meant.
    """
    import ast
    import re

    if isinstance(cell, list | tuple):
        return [str(key) for key in cell]
    if not isinstance(cell, str):
        return None
    text = cell.strip()
    if not text:
        return None
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        parsed = None
    if isinstance(parsed, list | tuple):
        return [str(key) for key in parsed]
    parts = [part.strip() for part in re.split(r"[;,|]", text) if part.strip()]
    return parts or None


def _validate_sensitivity_rows_keep_the_list(cfg_analysis: analysis_config, result: ValidationResult) -> None:
    """Refuse a sensitivity row that changes the adapter list (ADR-4, DR-12).

    The list is one property of the analysis, not of a member: the run plan enumerates the
    same keys over every member, and a row that overlays ``analysis.adapter_keys`` would build
    a member whose rules, flags and consolidated store disagree with the plan the primary
    emits. A row repeating the list verbatim is not a change and passes.
    """
    import pandas as pd

    if not bool(getattr(cfg_analysis, "toggle_sensitivity_analysis", False)):
        return
    sensitivity_path = getattr(cfg_analysis, "sensitivity_analysis", None)
    if sensitivity_path is None:
        return
    sensitivity_path = Path(sensitivity_path)
    if not sensitivity_path.is_file():
        return
    try:
        df = _read_sensitivity_file(sensitivity_path, getattr(cfg_analysis, "analysis_dir", None))
    except Exception:  # noqa: BLE001 -- an unparseable file is reported by its own check
        return
    listed = list(enabled_keys(cfg_analysis))
    for member_id, row in df.iterrows():
        # The member is named by its `member_id` cell when the file carries one (production files are
        # indexed by it too, but a hand-written CSV is not); the frame index is the fallback.
        label = row.get("member_id") if "member_id" in df.columns else None
        if label is None or (isinstance(label, float) and pd.isna(label)):
            label = member_id
        for column, value in row.items():
            name = str(column)
            if name not in ("adapter_keys", "analysis.adapter_keys"):
                continue
            if pd.isna(value):
                continue
            stated = _stated_adapter_keys(value)
            if stated == listed:
                continue
            result.add_error(
                field=f"sensitivity_analysis.row[{label}]",
                message=(
                    f"member_id={label} states {name} = {value!r}, but the analysis runs one list for "
                    f"every member: {listed}. A row that changes the adapter list would plan rules the "
                    f"primary's run plan does not enumerate."
                ),
                current_value=value,
                fix_hint=(
                    f"Drop the {name} column from the sensitivity file; the analysis's adapter_keys is the "
                    f"one place the list is stated"
                ),
            )


def report_adapter_list_change(analysis_dir: Path, adapter_keys: Any) -> str | None:
    """Print, then record, a change of the adapter list since this analysis last ran (DR-12).

    ADR-4 detects a change of the list between two runs of one analysis and prints it before
    launch, so an operator who edits the list learns that the run set just changed before the
    workflow is submitted rather than from a status report afterwards. The record lives under
    ``_status/`` and is compare-and-written, so an unchanged list writes nothing and moves no
    mtime. Returns the printed sentence, or ``None`` when the list is unchanged.
    """
    from hhemt.run_plan import adapter_list_change, record_adapter_keys

    message = adapter_list_change(analysis_dir, adapter_keys)
    if message is not None:
        print(message, flush=True)
    record_adapter_keys(analysis_dir, adapter_keys)
    return message


# ============================================================================
# Analysis Config Validators
# ============================================================================


def validate_analysis_config(cfg: analysis_config, cfg_hpc_system: Any | None = None) -> ValidationResult:
    """Validate analysis configuration.

    Checks:
    - Weather data file existence
    - Run-mode consistency (resource allocation)
    - Analysis toggle dependencies
    - HPC configuration sanity

    Args:
        cfg: Analysis configuration to validate

    Returns:
        ValidationResult with errors and warnings
    """
    result = ValidationResult(context="analysis_config")

    # Weather data checks
    _validate_weather_data(cfg, result)

    # Run-mode consistency checks (section 4)
    _validate_run_mode_consistency(cfg, result)

    # Analysis toggle dependencies (section 4)
    _validate_toggle_dependencies_analysis(cfg, result)

    # Model selection sanity: at least one adapter listed (ADR-4)
    _validate_model_selection(cfg, result)

    # HPC sanity checks (section 5)
    _validate_hpc_configuration(cfg, result, cfg_hpc_system=cfg_hpc_system)

    # A GPU-aware MPI is a property of a GPU run: on any other run mode the setting would be ignored.
    if cfg_hpc_system is not None and cfg_hpc_system.gpu_aware_mpi and cfg.run_mode != "gpu":
        result.add_error(
            field="hpc_system.gpu_aware_mpi",
            message=(
                f"gpu_aware_mpi is true in the HPC system config but analysis run_mode is {cfg.run_mode!r}; "
                "it would be ignored"
            ),
            current_value=True,
            fix_hint="Set gpu_aware_mpi: false in the HPC system config, or run_mode: gpu in the analysis config",
        )

    return result


def _validate_weather_data(cfg: analysis_config, result: ValidationResult):
    """Validate weather data files exist."""
    # FORCING-READ: preflight
    if cfg.weather_timeseries and not Path(cfg.weather_timeseries).exists():
        result.add_error(
            field="analysis.weather_timeseries",
            message="Weather timeseries file does not exist",
            # FORCING-READ: preflight
            current_value=str(cfg.weather_timeseries),
            fix_hint="Provide valid path to weather data file",
        )


def _validate_run_mode_consistency(cfg: analysis_config, result: ValidationResult):
    """Validate run_mode resource allocation consistency."""
    mode = cfg.run_mode
    mpi = cfg.n_mpi_procs or 1
    omp = cfg.n_omp_threads or 1
    gpus = cfg.n_gpus or 0
    nodes = cfg.n_nodes or 1

    if mode == "serial":
        if mpi > 1:
            result.add_error(
                field="analysis.n_mpi_procs",
                message=f"n_mpi_procs={mpi} not allowed for run_mode=serial",
                current_value=mpi,
                fix_hint="Set n_mpi_procs=1 or change run_mode",
            )
        if omp > 1:
            result.add_error(
                field="analysis.n_omp_threads",
                message=f"n_omp_threads={omp} not allowed for run_mode=serial",
                current_value=omp,
                fix_hint="Set n_omp_threads=1 or change run_mode to 'openmp'",
            )
        if gpus > 0:
            result.add_error(
                field="analysis.n_gpus",
                message=f"n_gpus={gpus} not allowed for run_mode=serial",
                current_value=gpus,
                fix_hint="Set n_gpus=0 or change run_mode to 'gpu'",
            )

    elif mode == "openmp":
        if mpi > 1:
            result.add_error(
                field="analysis.n_mpi_procs",
                message=f"n_mpi_procs={mpi} not allowed for run_mode=openmp",
                current_value=mpi,
                fix_hint="Set n_mpi_procs=1 or change run_mode to 'mpi' or 'hybrid'",
            )
        if omp <= 1:
            result.add_error(
                field="analysis.n_omp_threads",
                message="n_omp_threads must be > 1 for run_mode=openmp",
                current_value=omp,
                fix_hint="Set n_omp_threads > 1 or change run_mode to 'serial'",
            )
        if gpus > 0:
            result.add_error(
                field="analysis.n_gpus",
                message=f"n_gpus={gpus} not allowed for run_mode=openmp",
                current_value=gpus,
                fix_hint="Set n_gpus=0 or change run_mode to 'gpu'",
            )

    elif mode == "mpi":
        if mpi <= 1:
            result.add_error(
                field="analysis.n_mpi_procs",
                message="n_mpi_procs must be > 1 for run_mode=mpi",
                current_value=mpi,
                fix_hint="Set n_mpi_procs > 1 or change run_mode",
            )
        if gpus > 0:
            result.add_error(
                field="analysis.n_gpus",
                message=f"n_gpus={gpus} not allowed for run_mode=mpi",
                current_value=gpus,
                fix_hint="Set n_gpus=0 or change run_mode to 'gpu'",
            )
        if mpi < nodes:
            result.add_error(
                field="analysis.n_mpi_procs",
                message=f"n_mpi_procs ({mpi}) must be >= n_nodes ({nodes})",
                current_value=mpi,
                fix_hint=f"Set n_mpi_procs >= {nodes}",
            )
        if nodes > 1 and mpi % nodes != 0:
            result.add_error(
                field="analysis.n_mpi_procs",
                message=(
                    f"n_mpi_procs ({mpi}) is not divisible by n_nodes ({nodes}). "
                    f"SLURM distributes tasks as integers per node; the remainder "
                    f"concentrates extra tasks on one node and can exceed the per-node "
                    f"CPU limit (e.g. 2 tasks × cpus_per_task > node capacity)."
                ),
                current_value=mpi,
                fix_hint=f"Set n_mpi_procs to a multiple of n_nodes ({nodes}), e.g. {nodes * (mpi // nodes + 1)}",
            )

    elif mode == "hybrid":
        if mpi <= 1:
            result.add_error(
                field="analysis.n_mpi_procs",
                message="n_mpi_procs must be > 1 for run_mode=hybrid",
                current_value=mpi,
                fix_hint="Set n_mpi_procs > 1 or change run_mode",
            )
        if omp <= 1:
            result.add_error(
                field="analysis.n_omp_threads",
                message="n_omp_threads must be > 1 for run_mode=hybrid",
                current_value=omp,
                fix_hint="Set n_omp_threads > 1 or change run_mode",
            )
        if gpus > 0:
            result.add_error(
                field="analysis.n_gpus",
                message=f"n_gpus={gpus} not allowed for run_mode=hybrid",
                current_value=gpus,
                fix_hint="Set n_gpus=0 or change run_mode to 'gpu'",
            )
        if mpi < nodes:
            result.add_error(
                field="analysis.n_mpi_procs",
                message=f"n_mpi_procs ({mpi}) must be >= n_nodes ({nodes})",
                current_value=mpi,
                fix_hint=f"Set n_mpi_procs >= {nodes}",
            )
        if nodes > 1 and mpi % nodes != 0:
            result.add_error(
                field="analysis.n_mpi_procs",
                message=(
                    f"n_mpi_procs ({mpi}) is not divisible by n_nodes ({nodes}). "
                    f"SLURM distributes tasks as integers per node; the remainder "
                    f"concentrates extra tasks on one node and can exceed the per-node "
                    f"CPU limit (e.g. 2 tasks × cpus_per_task > node capacity)."
                ),
                current_value=mpi,
                fix_hint=f"Set n_mpi_procs to a multiple of n_nodes ({nodes}), e.g. {nodes * (mpi // nodes + 1)}",
            )

    elif mode == "gpu":
        if gpus < 1:
            result.add_error(
                field="analysis.n_gpus",
                message="n_gpus must be >= 1 for run_mode=gpu",
                current_value=gpus,
                fix_hint="Set n_gpus >= 1 or change run_mode",
            )
        if nodes > 1 and mpi < nodes:
            result.add_error(
                field="analysis.n_mpi_procs",
                message=f"Multi-node GPU requires n_mpi_procs ({mpi}) >= n_nodes ({nodes})",
                current_value=mpi,
                fix_hint=f"Set n_mpi_procs >= {nodes}",
            )
        if nodes > 1 and mpi % nodes != 0:
            result.add_error(
                field="analysis.n_mpi_procs",
                message=(
                    f"n_mpi_procs ({mpi}) is not divisible by n_nodes ({nodes}). "
                    f"SLURM distributes tasks as integers per node; the remainder "
                    f"concentrates extra tasks on one node and can exceed the per-node "
                    f"CPU limit (e.g. 2 tasks × cpus_per_task > node capacity)."
                ),
                current_value=mpi,
                fix_hint=f"Set n_mpi_procs to a multiple of n_nodes ({nodes}), e.g. {nodes * (mpi // nodes + 1)}",
            )


def _validate_toggle_dependencies_analysis(cfg: analysis_config, result: ValidationResult):
    """Validate analysis toggle dependencies."""
    # Sensitivity analysis requires sensitivity file
    if cfg.toggle_sensitivity_analysis:
        if cfg.sensitivity_analysis is None:
            result.add_error(
                field="analysis.sensitivity_analysis",
                message="Required when toggle_sensitivity_analysis=True",
                current_value=None,
                fix_hint="Set sensitivity_analysis path or set toggle_sensitivity_analysis=False",
            )

    # External boundaries require the boundary layer
    if cfg.toggle_external_boundaries:
        if cfg.external_boundary_gis is None:
            result.add_error(
                field="analysis.external_boundary_gis",
                message="Required when toggle_external_boundaries=True",
                current_value=None,
                fix_hint="Set external_boundary_gis path or set toggle_external_boundaries=False",
            )


def _read_sensitivity_file(path: Path, analysis_dir: Path | None = None):
    """Read the sensitivity file the way production does, so preflight and build accept the same files.

    Production (`TRITONSWMM_sensitivity_analysis._retrieve_df_setup`) calls the same reader, ``bundle._sheet``'s
    ``read_sensitivity_sheet``: `.csv` and `.xlsx` by the lower-cased extension, `ValueError` for any other (so a
    `.txt` file holding CSV text must fail here too rather than at workflow build), and every relative Path cell
    resolved against the sheet's base directory (the bundle root when the sheet is in a bundle, else
    ``analysis_dir``), never against the process working directory.
    """
    from hhemt.bundle._sheet import read_sensitivity_sheet

    return read_sensitivity_sheet(path, analysis_dir=analysis_dir)


def _validate_sensitivity_file_readable(cfg_analysis: analysis_config, result: ValidationResult):
    """Refuse a sensitivity file that exists but cannot be parsed.

    The one place preflight reports it. The validators that read the sensitivity file for a
    column or a row cap (``_validate_per_member_system_configs`` and its siblings) skip
    silently on a file they cannot parse, because this check has already said so; without it a
    corrupt or mislabeled ``.xlsx`` passed preflight and failed hours later at workflow build.
    A missing file is not reported here: ``is_file()`` gates the read, and the existence check
    belongs to the config validators.
    """

    if not cfg_analysis.toggle_sensitivity_analysis:
        return
    sensitivity_csv = cfg_analysis.sensitivity_analysis
    if sensitivity_csv is None:
        return
    sensitivity_csv = Path(sensitivity_csv)
    if not sensitivity_csv.is_file():
        return
    try:
        _read_sensitivity_file(sensitivity_csv, getattr(cfg_analysis, "analysis_dir", None))
    except Exception as exc:
        result.add_error(
            field="analysis.sensitivity_analysis",
            message=f"The sensitivity file exists but cannot be parsed: {type(exc).__name__}: {exc}",
            current_value=str(sensitivity_csv),
            fix_hint="Re-save the file as a valid .csv or .xlsx, or point sensitivity_analysis at a readable file",
        )


def _validate_rows_do_not_diverge_on_setup_shared_fields(
    df,
    cfg_analysis: analysis_config,
    effective_by_member: dict[str, system_config],
    result: ValidationResult,
    cfg_hpc_system=None,
):
    """Refuse rows of one compile target that differ in a field the target's one setup reads from its first row.

    ``effective_by_member`` holds the effective system config of every row: the master for a row with no overlay, the
    master with the row's ``system.*`` overlay otherwise, and the loaded config of a row's ``system_config_yaml``
    (``_load_yaml_row_system_configs``), so a YAML row is compared with a master or overlay row of its target and not
    only with another YAML. Rows are grouped as the builder groups
    them (``_SYSTEM_COMPILE_KEY_FIELDS`` plus the GPU hardware and backend the row's ensemble partition resolves to with
    ``resolve_gpu_target`` and ``cfg_hpc_system``, ``None`` meaning no hardware), so two rows the builder puts on one
    target are compared whatever their partition names are.

    Unconditionally shared inputs must match. The SWMM network must also match when the surface has storage
    dispositions, because the one storage-fill stage reads that network. Without storage filling, each member
    can use its own network.
    """
    from hhemt.config.hpc_system import resolve_gpu_target
    from hhemt.sensitivity_analysis import (
        _resolve_row_ensemble_partition,
        _system_compile_key,
        _system_setup_shared_fields,
    )

    primary_partition = getattr(cfg_analysis, "hpc_ensemble_partition", None)
    first_of_group: dict[tuple, tuple[str, dict, bool]] = {}
    for member_id, row in df.iterrows():
        member_id_str = str(member_id)
        cfg = effective_by_member.get(member_id_str)
        if cfg is None:
            continue
        partition = _resolve_row_ensemble_partition(row, primary_partition)
        key = (*_system_compile_key(cfg), *resolve_gpu_target(cfg_hpc_system, partition))
        dump = cfg.model_dump()
        has_storage = cfg.surface_preparation.storage is not None
        if key not in first_of_group:
            first_of_group[key] = (member_id_str, dump, has_storage)
            continue
        first_member, first_dump, first_has_storage = first_of_group[key]
        shared = _system_setup_shared_fields(has_storage=has_storage or first_has_storage)
        diverging = [name for name in sorted(shared) if dump.get(name) != first_dump.get(name)]
        if diverging:
            detail = "; ".join(
                f"system.{name} is {dump.get(name)!r} here and {first_dump.get(name)!r} on member_id={first_member}"
                for name in diverging
            )
            result.add_error(
                field=f"sensitivity_analysis.row[{member_id_str}]",
                message=(
                    f"member_id={member_id_str} shares a compile target with member_id={first_member} but differs in "
                    f"{len(diverging)} field(s) that are read once per compile target, from the first row, so this "
                    f"row's value would be discarded: {detail}."
                ),
                current_value=", ".join(diverging),
                fix_hint=(
                    "Give the field the same value on both rows, or differentiate a compile-key field "
                    "(target_dem_resolution, TRITONSWMM_extra_c_flags, TRITONSWMM_git_URL, TRITONSWMM_branch_key, "
                    "TRITONSWMM_software_directory) so the rows build separately."
                ),
            )


def _validate_distinct_checkouts_have_distinct_build_directories(
    df,
    cfg_analysis: analysis_config,
    effective_by_member: dict[str, system_config],
    result: ValidationResult,
    cfg_hpc_system=None,
):
    """Refuse two rows that name different checkouts but build in one directory.

    A build directory is ``TRITONSWMM_software_directory`` plus ``build_tritonswmm_cpu``, or
    ``build_tritonswmm_gpu`` with the hardware suffix, as ``TRITONSWMM_system`` derives it from the row's resolved
    hardware. Two rows whose ``TRITONSWMM_git_URL`` or ``TRITONSWMM_branch_key`` differ build as two targets, and
    would compile one after the other into the same directory, so the second target would run the first's binary
    or overwrite it. Rows with no software directory are not compared (the constructor refuses them).
    """
    from hhemt.config.hpc_system import resolve_gpu_target
    from hhemt.sensitivity_analysis import _resolve_row_ensemble_partition

    primary_partition = getattr(cfg_analysis, "hpc_ensemble_partition", None)
    first_at: dict[Path, tuple[str, tuple]] = {}
    for member_id, row in df.iterrows():
        member_id_str = str(member_id)
        cfg = effective_by_member.get(member_id_str)
        if cfg is None or cfg.TRITONSWMM_software_directory is None:
            continue
        hardware, backend = resolve_gpu_target(cfg_hpc_system, _resolve_row_ensemble_partition(row, primary_partition))
        build_name = "build_tritonswmm_cpu"
        if backend:
            build_name = f"build_tritonswmm_gpu_{hardware}" if hardware else "build_tritonswmm_gpu"
        build_dir = Path(cfg.TRITONSWMM_software_directory) / build_name
        checkout = (cfg.TRITONSWMM_git_URL, cfg.TRITONSWMM_branch_key)
        if build_dir not in first_at:
            first_at[build_dir] = (member_id_str, checkout)
            continue
        first_member, first_checkout = first_at[build_dir]
        if checkout != first_checkout:
            result.add_error(
                field=f"sensitivity_analysis.row[{member_id_str}]",
                message=(
                    f"rows {first_member} and {member_id_str} name different checkouts but one software directory "
                    f"({cfg.TRITONSWMM_software_directory}): TRITONSWMM_git_URL/TRITONSWMM_branch_key are "
                    f"{first_checkout!r} and {checkout!r}, and both would build in {build_dir}."
                ),
                current_value=str(cfg.TRITONSWMM_software_directory),
                fix_hint=(
                    "Give each checkout its own system.TRITONSWMM_software_directory, or give the rows the same "
                    "system.TRITONSWMM_git_URL and system.TRITONSWMM_branch_key."
                ),
            )


def _load_yaml_row_system_configs(df, cfg_system=None) -> dict[str, system_config]:
    """The loaded system config of every row that names a readable ``system_config_yaml``, by member id.

    The setup-shared comparison (``_validate_rows_do_not_diverge_on_setup_shared_fields``) needs a config for every row
    of a compile target, and a YAML row's config is the file's. A cell that is empty, is not a path, names a missing
    file or fails the loader gives no entry here: the YAML-loading loop of ``_validate_per_member_system_configs``
    reports each of those by name, and a row with no config cannot be compared. Each file is read once.
    """
    import pandas as pd

    from hhemt.bundle._sheet import load_member_system_config

    if "system_config_yaml" not in df.columns:
        return {}
    loaded_by_path: dict[Path, system_config | None] = {}
    by_member: dict[str, system_config] = {}
    for member_id, raw_path in df["system_config_yaml"].items():
        if pd.isna(raw_path) or str(raw_path).strip() == "":
            continue
        try:
            yaml_path = Path(raw_path).resolve()
        except (TypeError, ValueError):
            continue
        if yaml_path not in loaded_by_path:
            try:
                loaded_by_path[yaml_path] = (
                    load_member_system_config(yaml_path, primary=cfg_system) if yaml_path.is_file() else None
                )
            except Exception:
                loaded_by_path[yaml_path] = None
        loaded = loaded_by_path[yaml_path]
        if loaded is not None:
            by_member[str(member_id)] = loaded
    return by_member


def _validate_members_timeseries_discard_observation_points(
    df, cfg_system: system_config, cfg_analysis: analysis_config, system_by_member: dict, result: ValidationResult
) -> None:
    """Run the series-discard / observation-points refusal once per sensitivity member.

    A member's configs are built by plain ``model_validate`` and never pass ``preflight_validate``, so a row whose
    swept cells make the refused combination would otherwise run. The system side is the row's effective system
    config (``system_by_member``) and the analysis side is the master's config with the row's overlay merged the way
    ``sensitivity_analysis._create_members`` builds a member (``_member_analysis_overlay_cells``). The check itself is
    ``_validate_timeseries_discard_observation_points``, called with the member's configs. When the master's own
    pair is already refused the members are not repeated: every member would carry the same error.
    """
    import pydantic

    from hhemt.config.analysis import analysis_config as _analysis_config
    from hhemt.exceptions import ConfigurationError
    from hhemt.sensitivity_analysis import (
        _is_analysis_overlay_column,
        _is_hpc_overlay_column,
        _member_analysis_overlay_cells,
    )

    master = ValidationResult(context="master")
    _validate_timeseries_discard_observation_points(cfg_system, cfg_analysis, master)
    if master.errors or not callable(getattr(cfg_analysis, "model_dump", None)):
        # (A stand-in config of an existing test has no model_dump: the real model always has it.)
        return
    overlay_columns = [c for c in df.columns if _is_hpc_overlay_column(c) or _is_analysis_overlay_column(c)]
    for member_id, row in df.iterrows():
        member_id_str = str(member_id)
        member_system = system_by_member.get(member_id_str)
        if member_system is None:
            continue
        try:
            overlay = _member_analysis_overlay_cells(row[overlay_columns])
            member_analysis = _analysis_config.model_validate({**cfg_analysis.model_dump(), **overlay})
        except (ConfigurationError, pydantic.ValidationError):
            # A cell that does not form a config is reported by the member's own validators, not here.
            continue
        member = ValidationResult(context=f"member {member_id_str}")
        _validate_timeseries_discard_observation_points(member_system, member_analysis, member)
        for issue in member.errors:
            result.add_error(
                field=f"sensitivity_analysis.row[{member_id_str}]",
                message=f"member_id={member_id_str}: {issue.message}",
                current_value=issue.current_value,
                fix_hint=f"{issue.fix_hint}; or change the member row's cells",
            )


def _validate_members_coupling_diagnostics(
    df, cfg_system: system_config, cfg_analysis: analysis_config, system_by_member: dict, result: ValidationResult
) -> None:
    """Run the coupling-diagnostics refusals once per sensitivity member.

    A member's configs are built by plain ``model_validate`` and never pass ``preflight_validate``, so a row whose
    swept cells set ``swmm_coupling_interval`` above 1 over a SLOT setting or a SLOT model file would otherwise pass
    preflight and be refused only by the coupled-model writer. The member's configs are the row's effective system
    config and the master analysis config with the row's overlay merged as
    ``sensitivity_analysis._create_members`` builds a member. When the master's own pair is already refused the
    members are not repeated.
    """
    import pydantic

    from hhemt.config.analysis import analysis_config as _analysis_config
    from hhemt.exceptions import ConfigurationError
    from hhemt.sensitivity_analysis import (
        _is_analysis_overlay_column,
        _is_hpc_overlay_column,
        _member_analysis_overlay_cells,
    )

    master = ValidationResult(context="master")
    _validate_coupling_diagnostics(cfg_system, cfg_analysis, master)
    if master.errors or not callable(getattr(cfg_analysis, "model_dump", None)):
        # (A stand-in config of an existing test has no model_dump: the real model always has it.)
        return
    overlay_columns = [c for c in df.columns if _is_hpc_overlay_column(c) or _is_analysis_overlay_column(c)]
    for member_id, row in df.iterrows():
        member_id_str = str(member_id)
        member_system = system_by_member.get(member_id_str)
        if member_system is None:
            continue
        try:
            overlay = _member_analysis_overlay_cells(row[overlay_columns])
            member_analysis = _analysis_config.model_validate({**cfg_analysis.model_dump(), **overlay})
        except (ConfigurationError, pydantic.ValidationError):
            # A cell that does not form a config is reported by the member's own validators, not here.
            continue
        member = ValidationResult(context=f"member {member_id_str}")
        _validate_coupling_diagnostics(member_system, member_analysis, member)
        for issue in member.errors:
            result.add_error(
                field=f"sensitivity_analysis.row[{member_id_str}]",
                message=f"member_id={member_id_str}: {issue.message}",
                current_value=issue.current_value,
                fix_hint=f"{issue.fix_hint}; or change the member row's cells",
            )


def _validate_per_member_system_configs(
    cfg_system: system_config,
    cfg_analysis: analysis_config,
    result: ValidationResult,
    cfg_hpc_system=None,
):
    """Validate per-member system configs declared in the sensitivity CSV.

    Runs only when ``toggle_sensitivity_analysis=True`` AND the sensitivity CSV
    contains a ``system_config_yaml`` column. Implements the four Phase 4 checks:

    1. **Existence** — each non-null cell points to a YAML file on disk.
    2. **Validity** — each unique YAML loads cleanly through
       :func:`load_system_config` (Pydantic validation runs).
    3. **Model-toggle consistency** — every member system config enables
       the same model-type toggles as the master ``cfg_system``. The Snakefile
       is generated against the master's enabled model; a mismatch would
       silently route the wrong runner script.
    4. **Canonical-YAML correctness (post-dedup)** — YAMLs whose compile key
       (``sensitivity_analysis._SYSTEM_COMPILE_KEY_FIELDS``) matches must agree on every other
       ``cfg_system`` field.
    5. **Setup-shared divergence of rows** — every row (the master, the master with ``system.*`` overlay columns, or a
       row's ``system_config_yaml``) that shares a compile key with another must agree with it on every field in
       :func:`sensitivity_analysis._system_setup_shared_fields`. This check runs on overlay-only matrices.
    6. **One build directory per checkout** — rows that name different ``TRITONSWMM_git_URL`` or
       ``TRITONSWMM_branch_key`` must not share a build directory (see
       :func:`_validate_distinct_checkouts_have_distinct_build_directories`).

    Everything is skipped silently when no sensitivity analysis, no CSV path, a missing CSV file or an unreadable CSV
    makes the matrix unavailable; an unreadable CSV is reported by ``_validate_sensitivity_file_readable``, and the
    other upstream issues by their own validators. Checks 1-4 also need the ``system_config_yaml`` column, and the
    ``system.*`` overlay rows are checked (the overlay value validates, and check 5 runs) with or without it.
    """
    import pandas as pd

    if not cfg_analysis.toggle_sensitivity_analysis:
        return
    sensitivity_csv = cfg_analysis.sensitivity_analysis
    if sensitivity_csv is None:
        return
    sensitivity_csv = Path(sensitivity_csv)
    if not sensitivity_csv.is_file():
        return

    try:
        # The sensitivity setup may be .csv or .xlsx; both branches in
        # downstream code use pandas. Read header-only to detect the column,
        # then full payload only when the column is present.
        df = _read_sensitivity_file(sensitivity_csv, getattr(cfg_analysis, "analysis_dir", None))
    except Exception:
        return

    # Phase 1 gates fire regardless of system_config_yaml column presence.
    from hhemt.sensitivity_analysis import (
        _SYSTEM_COMPILE_KEY_FIELDS,
        _is_system_overlay_column,
        _strip_system_prefix,
    )

    overlay_columns_present = sorted(c for c in df.columns if c.startswith("system.") and _is_system_overlay_column(c))
    # The effective system config of every row that names no system_config_yaml, for the setup-shared divergence check
    # below: the master's own config for a row with no overlay, the master with the overlay for a row with one.
    effective_by_member: dict[str, system_config] = {}
    for member_id, row in df.iterrows():
        member_id_str = str(member_id)
        yaml_cell = row.get("system_config_yaml") if "system_config_yaml" in df.columns else None
        yaml_specified = "system_config_yaml" in df.columns and not pd.isna(yaml_cell) and str(yaml_cell).strip() != ""
        overlay_cells = {_strip_system_prefix(c): row[c] for c in overlay_columns_present if not pd.isna(row[c])}
        if overlay_cells and yaml_specified:
            result.add_error(
                field=f"sensitivity_analysis.row[{member_id_str}]",
                message=(
                    f"member_id={member_id_str}: row specifies both system_config_yaml "
                    f"({yaml_cell}) and system.* overlay column(s) {sorted(overlay_cells)}; "
                    f"mutually exclusive — choose one mechanism per row."
                ),
                current_value=None,
                fix_hint="Pick one mechanism per row.",
            )
            continue
        if overlay_cells:
            import pydantic

            try:
                effective_by_member[member_id_str] = system_config.model_validate(
                    {
                        **cfg_system.model_dump(),
                        **overlay_cells,
                    }
                )
            except pydantic.ValidationError as exc:
                result.add_error(
                    field=f"sensitivity_analysis.row[{member_id_str}]",
                    message=(
                        f"member_id={member_id_str}: system.* overlay-column values failed "
                        f"SystemConfig validation: {exc}"
                    ),
                    current_value=None,
                    fix_hint="Correct the overlay-column value(s).",
                )
        elif not yaml_specified:
            effective_by_member[member_id_str] = cfg_system

    if "gpu_hardware_override" in df.columns:
        result.add_error(
            field="sensitivity_analysis.gpu_hardware_override",
            message=(
                "Column `gpu_hardware_override` is retired in this toolkit version. "
                "Replace with `system.gpu_hardware` (prefixed-column convention)."
            ),
            current_value=None,
            fix_hint="Rename the column to `system.gpu_hardware`.",
        )

    # Every row is compared on the setup-shared fields, YAML rows included: a YAML row that shares a target with a
    # master or overlay row would otherwise have its setup-shared values discarded in favour of the first row's,
    # unreported. The checkout check below keeps its own population (rows with no YAML).
    system_by_member = {**effective_by_member, **_load_yaml_row_system_configs(df, cfg_system)}
    _validate_rows_do_not_diverge_on_setup_shared_fields(df, cfg_analysis, system_by_member, result, cfg_hpc_system)
    _validate_members_timeseries_discard_observation_points(df, cfg_system, cfg_analysis, system_by_member, result)
    _validate_members_coupling_diagnostics(df, cfg_system, cfg_analysis, system_by_member, result)
    _validate_distinct_checkouts_have_distinct_build_directories(
        df, cfg_analysis, effective_by_member, result, cfg_hpc_system
    )

    if "system_config_yaml" not in df.columns:
        return

    from hhemt.bundle._sheet import load_member_system_config

    loaded_by_path: dict[Path, system_config] = {}

    for raw_path in df["system_config_yaml"]:
        if pd.isna(raw_path) or (isinstance(raw_path, str) and raw_path == ""):
            continue  # Null cell → falls back to master; out of scope here.
        try:
            yaml_path = Path(raw_path).resolve()
        except (TypeError, ValueError):
            result.add_error(
                field="sensitivity_analysis.system_config_yaml",
                message=f"Value {raw_path!r} is not a valid path.",
                current_value=raw_path,
                fix_hint="Provide a path string pointing to a system config YAML.",
            )
            continue
        if yaml_path in loaded_by_path:
            continue
        if not yaml_path.is_file():
            result.add_error(
                field="sensitivity_analysis.system_config_yaml",
                message=f"Referenced system config YAML does not exist: {yaml_path}",
                current_value=str(yaml_path),
                fix_hint="Create the YAML or correct the path in the sensitivity CSV.",
            )
            continue
        try:
            loaded = load_member_system_config(yaml_path, primary=cfg_system)
        except Exception as exc:
            result.add_error(
                field="sensitivity_analysis.system_config_yaml",
                message=f"Failed to load {yaml_path}: {exc}",
                current_value=str(yaml_path),
                fix_hint="Fix the system config YAML to satisfy the system_config schema.",
            )
            continue
        loaded_by_path[yaml_path] = loaded

    # The member selection is not compared here any more: the model selection is ONE analysis-level
    # list (ADR-4), so every member of an analysis runs the same adapters by construction, and a
    # system config no longer carries a selection at all.

    # Post-dedup canonical-YAML correctness: group by compile-relevant tuple,
    # require agreement on every non-dedup-key cfg_system field within a group.
    if not loaded_by_path:
        return
    # Phase-4 (4c): gpu_hardware/gpu_compilation_backend were retired off system_config
    # (now partition-axis-derived), so they are no longer per-sub-YAML consistency
    # dimensions here — the compile-dedup gpu pairing lives in
    # sensitivity_analysis._build_unique_system_targets. The remaining dedup dimensions are
    # the system_config fields in sensitivity_analysis._SYSTEM_COMPILE_KEY_FIELDS, the same
    # ones the builder keys on.
    from hhemt.sensitivity_analysis import _system_compile_key

    groups: dict[tuple, list[tuple[Path, system_config]]] = {}
    for path, loaded in loaded_by_path.items():
        groups.setdefault(_system_compile_key(loaded), []).append((path, loaded))
    dedup_key_fields = set(_SYSTEM_COMPILE_KEY_FIELDS)
    for entries in groups.values():
        if len(entries) < 2:
            continue
        base_path, base = entries[0]
        base_dump = base.model_dump()
        for other_path, other in entries[1:]:
            other_dump = other.model_dump()
            for field_name in base_dump:
                if field_name in dedup_key_fields:
                    continue
                if base_dump.get(field_name) != other_dump.get(field_name):
                    result.add_error(
                        field="sensitivity_analysis.system_config_yaml",
                        message=(
                            f"YAMLs collapse to the same compile target but differ "
                            f"on non-compile-relevant field {field_name!r}: "
                            f"{base_path} has {base_dump[field_name]!r}, "
                            f"{other_path} has {other_dump[field_name]!r}. "
                            "Reconcile the YAMLs or split the members into "
                            "different compile targets."
                        ),
                        current_value=None,
                        fix_hint=(
                            "Either align the divergent field across the collapsing "
                            "YAMLs, or differentiate the dedup-key fields so the "
                            "members no longer collapse."
                        ),
                    )
                    break  # First divergence per pair is enough.


def _validate_per_row_partition_requires_batch_job(
    cfg_analysis: analysis_config,
    result: ValidationResult,
):
    """Per-row partition variation requires batch_job mode (DQ6 fail-loud guard).

    Under partition-as-sensitivity-axis, a sensitivity CSV may declare an
    ``hpc.partition`` (canonical) or ``analysis.hpc_ensemble_partition`` (legacy)
    overlay column to vary the ensemble partition per row. >1 distinct partition
    value is structurally incompatible with
    ``multi_sim_run_method='1_job_many_srun_tasks'`` (one SLURM allocation cannot
    span partitions). batch_job mode submits each sim as an independent sbatch, so
    per-sim partition is fine. Fail loud at preflight.

    Runs only when ``toggle_sensitivity_analysis=True`` AND the CSV is readable AND
    a partition overlay column is present. Skipped silently otherwise.
    """

    if not cfg_analysis.toggle_sensitivity_analysis:
        return
    if cfg_analysis.multi_sim_run_method != "1_job_many_srun_tasks":
        return  # batch_job + local support per-row partition; only the single-allocation mode does not.
    sensitivity_csv = cfg_analysis.sensitivity_analysis
    if sensitivity_csv is None:
        return
    sensitivity_csv = Path(sensitivity_csv)
    if not sensitivity_csv.is_file():
        return
    try:
        df = _read_sensitivity_file(sensitivity_csv, getattr(cfg_analysis, "analysis_dir", None))
    except Exception:
        return

    # The partition axis may be spelled `hpc.partition` (canonical) or
    # `analysis.hpc_ensemble_partition` (legacy). Both resolve to the same field.
    partition_cols = [c for c in df.columns if c in ("hpc.partition", "analysis.hpc_ensemble_partition")]
    distinct_partitions: set = set()
    for c in partition_cols:
        distinct_partitions |= {str(v) for v in df[c].dropna().tolist() if str(v).strip() != ""}
    if len(distinct_partitions) > 1:
        result.add_error(
            field="analysis.multi_sim_run_method",
            message=(
                f"Sensitivity CSV varies the ensemble partition across rows "
                f"(distinct partitions: {sorted(distinct_partitions)}), which is "
                f"incompatible with multi_sim_run_method='1_job_many_srun_tasks' "
                f"(one SLURM allocation cannot span partitions). "
                f"Use multi_sim_run_method='batch_job' for cross-partition "
                f"(cross-hardware) sensitivity experiments."
            ),
            current_value=cfg_analysis.multi_sim_run_method,
            fix_hint="Set multi_sim_run_method='batch_job' in the analysis config.",
        )


def _validate_hpc_configuration(
    cfg: analysis_config,
    result: ValidationResult,
    cfg_hpc_system: Any | None = None,
):
    """Validate HPC configuration sanity.

    ``cfg_hpc_system`` (typed ``Any`` to avoid a circular import from
    ``config.hpc_system``) is the per-HPC-system config when supplied; when it
    is ``None`` the Phase-2 per-partition runtime preflight is skipped so the
    validation result is byte-identical to today (R2).
    """
    method = cfg.multi_sim_run_method

    if method == "1_job_many_srun_tasks":
        # Require hpc_total_nodes for this mode
        if cfg.hpc_total_nodes is None or cfg.hpc_total_nodes < 1:
            result.add_error(
                field="analysis.hpc_total_nodes",
                message="Required for multi_sim_run_method='1_job_many_srun_tasks'",
                current_value=cfg.hpc_total_nodes,
                fix_hint="Set hpc_total_nodes to desired node count (e.g., 4)",
            )

        # Require total job duration
        if cfg.hpc_total_job_duration_min is None or cfg.hpc_total_job_duration_min < 1:
            result.add_error(
                field="analysis.hpc_total_job_duration_min",
                message="Required for multi_sim_run_method='1_job_many_srun_tasks'",
                current_value=cfg.hpc_total_job_duration_min,
                fix_hint="Set hpc_total_job_duration_min (e.g., 120 for 2 hours)",
            )

    if method == "batch_job":
        if cfg.hpc_total_job_duration_min is None or cfg.hpc_total_job_duration_min < 1:
            result.add_error(
                field="analysis.hpc_total_job_duration_min",
                message="Required for multi_sim_run_method='batch_job'",
                current_value=cfg.hpc_total_job_duration_min,
                fix_hint="Set hpc_total_job_duration_min (e.g., 720 for 12 hours)",
            )

        # Phase-4 (4d): hpc_max_simultaneous_sims moved to hpc_system_config.max_concurrent_jobs.
        _max_concurrent = cfg_hpc_system.max_concurrent_jobs if cfg_hpc_system is not None else None
        if _max_concurrent is None or _max_concurrent < 1:
            result.add_error(
                field="hpc_system_config.max_concurrent_jobs",
                message="Required for multi_sim_run_method='batch_job'",
                current_value=_max_concurrent,
                fix_hint="Set hpc_system_config.max_concurrent_jobs (e.g., 32)",
            )

        if not cfg.hpc_ensemble_partition:
            result.add_error(
                field="analysis.hpc_ensemble_partition",
                message="Required for multi_sim_run_method='batch_job'",
                current_value=cfg.hpc_ensemble_partition,
                fix_hint="Set hpc_ensemble_partition",
            )

        # Phase-4 (4d): account + login_node moved to hpc_system_config.
        _account = cfg_hpc_system.default_account if cfg_hpc_system is not None else None
        if not _account:
            result.add_error(
                field="hpc_system_config.default_account",
                message="Required for multi_sim_run_method='batch_job'",
                current_value=_account,
                fix_hint="Set hpc_system_config.default_account",
            )

        _login_node = cfg_hpc_system.login_node if cfg_hpc_system is not None else None
        if not _login_node:
            result.add_warning(
                field="hpc_system_config.login_node",
                message=(
                    "hpc_system_config.login_node is not set. If your cluster uses round-robin login "
                    "load balancing (e.g., login.hpc.virginia.edu routes to different nodes), tmux "
                    "reattach commands may not work from a new SSH session. The toolkit will auto-detect "
                    "and store the submission node hostname as a fallback, but setting login_node "
                    "explicitly is recommended."
                ),
                current_value=None,
                fix_hint=(
                    "Set hpc_system_config.login_node to your specific login node (e.g., 'login1.hpc.virginia.edu')"
                ),
            )

    # Phase 2 (R5): per-rule runtime <= partition max_runtime preflight.
    # Net-new bound; no native enforcement exists (snakemake FQ3). Gated on
    # batch_job mode AND a present cfg_hpc_system, so when no hpc_system_config
    # is supplied this is a no-op (R2 byte-identity). Phase 3 adds the
    # 1_job_many_srun_tasks `hpc_total_job_duration_min` bound separately.
    if method == "batch_job" and cfg_hpc_system is not None:
        # Per-rule (runtime_min, partition) pairs mirror the batch_job emitter
        # in workflow.py: sim rules target hpc_ensemble_partition; setup/prep/
        # process/consolidate target hpc_setup_and_analysis_processing_partition.
        # The literal runtime (30, consolidation) mirrors the workflow.py emitter constants
        # verbatim; an emitter runtime edit must update both. Output processing is
        # NOT a literal and has not been one since acbb8a48: workflow.py:2903 emits
        # cfg.hpc_runtime_min_for_sim_output_processing (default 240), so this row
        # reads the same field. It carried a hardcoded 120 until this change --
        # half the emitted value, in the PERMISSIVE direction: a partition whose
        # max_runtime fell in [120, 240) passed preflight and had its process jobs
        # rejected or walltime-killed at submit. The emitter was fixed and its
        # mirror was not.
        sim_partition = cfg.hpc_ensemble_partition
        proc_partition = cfg.hpc_setup_and_analysis_processing_partition
        # (rule_label, partition_name, requested_runtime_min, is_hardcoded_literal)
        per_rule_runtimes = [
            (
                "simulation (run_triton/run_tritonswmm/run_swmm)",
                sim_partition,
                cfg.hpc_time_min_per_sim or 30,
                False,
            ),
            ("setup", proc_partition, cfg.hpc_runtime_min_for_setup, False),
            ("scenario preparation", proc_partition, cfg.prepare_runtime_min, False),
            (
                "output processing",
                proc_partition,
                cfg.hpc_runtime_min_for_sim_output_processing,
                False,
            ),
            ("consolidation", proc_partition, 30, True),
        ]
        for rule_label, partition_name, requested, is_literal in per_rule_runtimes:
            if partition_name is None or requested is None:
                continue  # partition/field-presence errors already emitted above
            spec = cfg_hpc_system.partitions.get(partition_name)
            if spec is None:
                result.add_error(
                    field="hpc_system.partitions",
                    message=(
                        f"Rule '{rule_label}' targets partition "
                        f"'{partition_name}', which is not declared in the "
                        f"hpc_system_config partitions block."
                    ),
                    current_value=partition_name,
                    fix_hint=(
                        f"Add a '{partition_name}' entry to the hpc_system_config "
                        f"partitions block, or change the analysis_config partition "
                        f"field to a declared partition: "
                        f"{sorted(cfg_hpc_system.partitions)}"
                    ),
                )
                continue
            cap = spec.max_runtime
            if cap is not None and requested > cap:
                if is_literal:
                    fix = (
                        f"The '{rule_label}' rule uses a fixed {requested}-min "
                        f"runtime estimate. Raise partition '{partition_name}' "
                        f"max_runtime to >= {requested} in hpc_system_config (or "
                        f"assign this rule a partition with a higher cap)."
                    )
                else:
                    fix = (
                        f"Reduce the requested runtime, raise partition "
                        f"'{partition_name}' max_runtime to >= {requested} in "
                        f"hpc_system_config, or choose a partition with a higher cap."
                    )
                result.add_error(
                    field=f"hpc_system.partitions.{partition_name}.max_runtime",
                    message=(
                        f"Rule '{rule_label}' requests {requested} min on "
                        f"partition '{partition_name}', exceeding its "
                        f"max_runtime cap of {cap} min."
                    ),
                    current_value=requested,
                    fix_hint=fix,
                )

    # Phase 3 (R5): one-big-job total-job-duration <= partition max_runtime.
    # The `#SBATCH --time` the 1_job_many_srun_tasks script emits
    # (_generate_single_job_submission_script) is hpc_total_job_duration_min on
    # the hpc_ensemble_partition; a request exceeding the partition cap is the
    # most common cryptic whole-allocation SLURM rejection (snakemake FQ3). The
    # bound is net-new (no native enforcement) and gated on a present
    # cfg_hpc_system, so cfg_hpc_system is None is a no-op (R2 byte-identity).
    if method == "1_job_many_srun_tasks" and cfg_hpc_system is not None:
        partition_name = cfg.hpc_ensemble_partition
        requested = cfg.hpc_total_job_duration_min
        if partition_name is not None and requested is not None:
            spec = cfg_hpc_system.partitions.get(partition_name)
            if spec is None:
                result.add_error(
                    field="hpc_system.partitions",
                    message=(
                        f"The 1_job_many_srun_tasks allocation targets partition "
                        f"'{partition_name}', which is not declared in the "
                        f"hpc_system_config partitions block."
                    ),
                    current_value=partition_name,
                    fix_hint=(
                        f"Add a '{partition_name}' entry to the hpc_system_config "
                        f"partitions block, or change hpc_ensemble_partition to a "
                        f"declared partition: {sorted(cfg_hpc_system.partitions)}"
                    ),
                )
            else:
                cap = spec.max_runtime
                if cap is not None and requested > cap:
                    result.add_error(
                        field=f"hpc_system.partitions.{partition_name}.max_runtime",
                        message=(
                            f"The 1_job_many_srun_tasks allocation requests "
                            f"{requested} min (hpc_total_job_duration_min) on "
                            f"partition '{partition_name}', exceeding its "
                            f"max_runtime cap of {cap} min."
                        ),
                        current_value=requested,
                        fix_hint=(
                            f"Reduce hpc_total_job_duration_min, raise partition "
                            f"'{partition_name}' max_runtime to >= {requested} in "
                            f"hpc_system_config, or choose a partition with a higher cap."
                        ),
                    )


# ============================================================================
# Data Cross-Consistency Validators
# ============================================================================


def validate_data_consistency(
    cfg_system: system_config,
    cfg_analysis: analysis_config,
) -> ValidationResult:
    """Validate data cross-consistency (section 7 from checklist).

    Checks:
    - Event identifier alignment (weather timeseries vs event summary)
    - Rainfall variable existence in the weather file
    - Units validation (rainfall_units)
    - CSV column existence
    - Coupling-diagnostics settings against the coupled model, the SWMM model's ROUTING_STEP, the links file and
      the execution environment

    Args:
        cfg_system: System configuration
        cfg_analysis: Analysis configuration

    Returns:
        ValidationResult with errors and warnings
    """
    result = ValidationResult(context="data_consistency")

    # Event alignment checks
    _validate_event_alignment(cfg_analysis, result)

    # Water-level boundary data checks
    _validate_water_level_boundary_data(cfg_analysis, result)

    # Units validation
    _validate_units(cfg_analysis, result)

    # The coupling-diagnostics group: each setting acts on the coupled model only and is a silent no-op without it,
    # and two of the three read a file (the SWMM model, the links list). Called from here and not from
    # ``preflight_validate`` itself because these are the checks that need BOTH configs and a data file, and the
    # partition-caps test of ``preflight_validate`` derives its list of silenced validators from the direct callees
    # of ``preflight_validate``, so a new direct callee obliges an edit to that test's tuple.
    _validate_coupling_diagnostics(cfg_system, cfg_analysis, result)
    _validate_swmm_report_step(cfg_system, cfg_analysis, result)
    _validate_extra_c_flags(cfg_system, cfg_analysis, result)

    return result


def _validate_event_alignment(cfg: analysis_config, result: ValidationResult):
    """Validate event identifiers align between weather data and event summary.

    This is a best-effort check - we verify the files exist and can be opened,
    but detailed alignment checking requires loading the actual data, which is
    expensive. Full alignment verification happens at runtime in Analysis class.
    """
    # Basic file existence already checked in _validate_weather_data()
    # For now, we just ensure both are specified when needed
    if cfg.weather_event_summary_csv is None:
        result.add_warning(
            field="analysis.weather_event_summary_csv",
            message="Event summary CSV not specified",
            current_value=None,
            fix_hint="Provide weather_event_summary_csv path for event metadata tracking",
        )


def _validate_event_window_columns(cfg_analysis: analysis_config, result: ValidationResult) -> None:
    """Name the window CSV's two columns, and check they exist -- at SUBMIT time.

    A no-op unless `weather_event_windows_csv` is set, so every config without the file
    is untouched.

    This duplicates no logic: it calls the same `assert_window_columns_declared` the
    consumer calls, and converts its `ConfigurationError` into an accumulated preflight
    error so the operator sees it beside every other config complaint instead of one at
    a time. The consumer keeps its own raise as the runtime backstop, because preflight
    is NOT on the production path -- `Toolkit.run` has no preflight call and
    `run_experiment` ends at `tk.run(...)`. Preflight is what saves an allocation; the
    consumer is what always fires.
    """
    import pandas as pd

    from hhemt.scenario import assert_window_columns_declared

    # Same presence-guard rule as `_validate_selected_event_forcing_extent` above, and
    # the same reason: this function is NEW at the `preflight_validate` level, so it is
    # the second place the widened call graph reaches a stub config. Confirmed by
    # measurement rather than assumed -- making only the sibling guard tolerant moved
    # the AttributeError to exactly this line.
    csv = getattr(cfg_analysis, "weather_event_windows_csv", None)
    if not csv or not Path(csv).exists():
        return
    try:
        # Header only -- the column NAMES are the whole question here, and a window CSV
        # for a 3,798-event ensemble is not worth reading in full to answer it.
        columns = list(pd.read_csv(csv, nrows=0).columns)
    except Exception:
        return  # unreadable-file failures are surfaced by the path checks above
    try:
        assert_window_columns_declared(cfg_analysis, columns, csv)
    except ConfigurationError as exc:
        result.add_error(
            field="analysis.weather_event_windows_csv",
            message=str(exc),
            current_value=str(csv),
            fix_hint=getattr(exc, "fix_hint", "") or "See the message above.",
        )


def _validate_selected_event_forcing_extent(
    cfg_analysis: analysis_config, cfg_system: system_config, result: ValidationResult
) -> None:
    """Fail fast, at submit time, on any selected event whose forcing is incomplete.

    COMPLETENESS, not extent. Measuring how much of the axis is populated was itself
    the toolkit deciding what an event's real extent is -- the thing [Q85] scrubs. What
    preflight owes the user is one early answer: is this event's forcing complete over
    the window they declared.

    Takes BOTH configs and is called from `preflight_validate`, not from
    `_validate_water_level_boundary_data`. It lived inside the latter only because that is where
    the NetCDF happened to already be open, which is a coincidence of implementation
    rather than a statement about what the check IS; threading `cfg_system` through a
    water-level boundary validator to reach a whole-analysis check would preserve that
    coincidence in the type signature.

    Checks RULE (1) -- the variables the forcing WRITERS consume -- via the same
    `_forcing_variables` helper the choke point uses, so preflight and scenario prep
    cannot disagree about what "complete" means.
    """
    import pandas as pd
    import xarray as xr

    from hhemt.scenario import _forcing_variables, resolve_event_window

    # FORCING-READ: preflight
    # PRESENCE GUARDS use getattr; every SUBSTANTIVE read below does not. The rule is
    # deliberate and narrow: this check is re-parented into `preflight_validate`, which
    # widened the call graph under four test files that drive preflight with a
    # SimpleNamespace stub. `getattr` here is behaviourally identical in production --
    # a real `analysis_config` is a Pydantic model and ALWAYS carries both fields, so
    # the default can never be taken -- and it differs only for a config object that
    # never declared a weather file, which is exactly the case this early-return exists
    # to skip. Blanket-getattr'ing the other reads would be a different and worse
    # thing: it would turn a genuine misspelled attribute from a loud AttributeError
    # into a silent skip of the whole completeness check, at every site it was applied.
    weather_path = getattr(cfg_analysis, "weather_timeseries", None)
    if not weather_path or not Path(weather_path).exists():
        return
    events_csv = getattr(cfg_analysis, "weather_events_to_simulate", None)
    if not events_csv or not Path(events_csv).exists():
        return

    time_dim = cfg_analysis.weather_time_series_timestep_dimension_name
    forcing_vars = _forcing_variables(cfg_analysis, cfg_system)
    if not forcing_vars:
        return
    try:
        df_sims = pd.read_csv(events_csv).loc[:, cfg_analysis.weather_event_indices]
        # FORCING-READ: preflight
        ds = xr.open_dataset(weather_path, engine="h5netcdf")
    except Exception:
        return  # file-level failures are surfaced by the checks above

    # CLIP BEFORE COUNTING. This is the whole point of the check and it was the defect:
    # the count was taken over `ds.sel(**sel)` -- the full shared axis -- while this
    # function's own message claimed it was taken "over the declared window". On a
    # rectangular NaN-padded master that reports exactly
    # (n_forcing_vars x steps_outside_the_window) for an event whose forcing is COMPLETE
    # inside it, which rejected 70 of 71 real observed events at `8244914f`.
    #
    # The no-CSV branch is skipped deliberately rather than resolved-then-clipped. With
    # no window CSV the declared window IS the full coordinate extent, so the clip is
    # the identity -- and `resolve_event_window` would re-open the master NetCDF once
    # per event to rediscover endpoints this loop already holds.
    windows_csv = cfg_analysis.weather_event_windows_csv
    window_cache: dict = {}
    incomplete: list[tuple[str, int]] = []
    unresolved: list[tuple[str, str]] = []
    with ds:
        for _, row in df_sims.iterrows():
            sel = {k: row[k] for k in cfg_analysis.weather_event_indices}
            label = ", ".join(f"{k}={v}" for k, v in sel.items())
            try:
                sub = ds.sel(**sel)
            except Exception:
                continue
            n_window = int(sub.sizes.get(time_dim, 0))
            if windows_csv is not None:
                try:
                    start, end = resolve_event_window(cfg_analysis, sel, cache=window_cache)
                except ConfigurationError as exc:
                    # A window that cannot be resolved is its own defect with its own
                    # remedy; reporting it as "incomplete forcing" would name the wrong
                    # cause. Accumulated rather than raised so preflight still returns
                    # every other finding in one pass.
                    unresolved.append((label, str(exc).strip().splitlines()[-1].strip()))
                    continue
                # .sel(slice) never raises: an off-grid endpoint snaps inward and an
                # out-of-range one yields an empty selection, which the zero-length arm
                # below reports rather than passing vacuously.
                sub = sub.sel({time_dim: slice(start, end)})
                n_window = int(sub.sizes.get(time_dim, 0))
                if n_window == 0:
                    unresolved.append((label, f"the declared window {start} .. {end} selects ZERO timesteps"))
                    continue
            # `time_dim in sub[v].dims` keeps a DIMENSIONLESS variable out of the count
            # -- `first_obs_tstep_w_rainfall` is scalar on the real observed-event file,
            # and it is a broadcast of exactly that variable that blinded the retired
            # detector. Do not replace this with a whole-Dataset reduction.
            n_missing = sum(
                int(sub[v].isnull().sum().values)
                for v in forcing_vars
                if v in sub.data_vars and time_dim in sub[v].dims
            )
            if n_missing:
                incomplete.append((label, n_missing, n_window))

    if unresolved:
        shown_u = "; ".join(f"{lab}: {why}" for lab, why in unresolved[:5])
        result.add_error(
            field="analysis.weather_event_windows_csv",
            message=(
                f"{len(unresolved)} of {len(df_sims)} selected event(s) have no usable "
                f"declared window: {shown_u}" + (" ..." if len(unresolved) > 5 else "")
            ),
            current_value=str(cfg_analysis.weather_event_windows_csv),
            fix_hint=(
                "One row per simulated event, keyed on weather_event_indices, with start "
                "and end stamps on the weather file's OWN time axis."
            ),
        )

    if incomplete:
        # The window step count travels with every finding, so a future regression to a
        # full-axis count is legible in the message itself rather than only by arithmetic.
        shown = ", ".join(f"{lab} ({n} missing of {w} window steps)" for lab, n, w in incomplete[:5])
        result.add_error(
            field="analysis.weather_events_to_simulate",
            message=(
                f"{len(incomplete)} of {len(df_sims)} selected event(s) carry MISSING "
                f"VALUES in their forcing over the declared window: {shown}"
                + (" ..." if len(incomplete) > 5 else "")
                + f". Source: {cfg_analysis.weather_timeseries}. The toolkit will not "
                "pad, interpolate, or trim input weather to work around this."
            ),
            current_value=str(cfg_analysis.weather_events_to_simulate),
            fix_hint=(
                "Declare each event's window explicitly and make the forcing complete "
                "inside it. In your analysis config set:\n"
                "    weather_event_windows_csv: /path/to/event_windows.csv\n"
                "    weather_event_start_column: window_start\n"
                "    weather_event_end_column: window_end\n"
                "One row per simulated event, with the columns named in "
                "weather_event_indices identifying the event, plus the two datetime "
                "columns named above carrying stamps on the weather file's OWN time "
                "axis. Every timestep between start and end (inclusive) must be present "
                "for every forcing variable."
            ),
        )


def _validate_water_level_boundary_data(cfg: analysis_config, result: ValidationResult):
    """Validate that the rainfall variable the report panels read exists in the weather NetCDF.

    The water-level boundary has its own pass, ``_validate_external_boundaries``, because its checks need the system
    config, the boundary layer and the SWMM model as well as the weather file.
    """
    # Check spatial-mean rainfall datavar exists in the weather NetCDF.
    # Renderers (per_sim_peak_flood_depth / per_sim_conduit_flow event-hydrology
    # panels) read this variable; configuration drift here would surface as
    # KeyError deep in HPC.
    # FORCING-READ: preflight
    if cfg.weather_timeseries and Path(cfg.weather_timeseries).exists():
        try:
            import xarray as xr

            # FORCING-READ: preflight
            with xr.open_dataset(cfg.weather_timeseries, engine="h5netcdf") as ds:
                avail = list(ds.data_vars)
                rain_name = cfg.weather_time_series_spatial_mean_rainfall_datavar
                if rain_name not in ds.data_vars:
                    result.add_error(
                        field="analysis.weather_time_series_spatial_mean_rainfall_datavar",
                        message=(
                            f"Rainfall data variable '{rain_name}' not found in "
                            f"weather_timeseries NetCDF. Available: {avail}"
                        ),
                        current_value=rain_name,
                        fix_hint=(f"Set weather_time_series_spatial_mean_rainfall_datavar to one of: {avail}"),
                    )
        except Exception:
            # NetCDF open failures are caught by other checks; don't surface here.
            pass


def _add_boundary_problems(result: ValidationResult, problems, *, warnings: bool = False) -> None:
    """Turn each boundary ``Problem`` into one issue carrying its ``Write:`` and ``Edit:`` blocks."""
    add = result.add_warning if warnings else result.add_error
    for p in problems:
        add(
            field=p.field,
            message=p.message,
            current_value=p.current_value,
            fix_hint=p.fix_hint,
            config_line=p.config_line,
            layer_edit=p.layer_edit,
        )


def _validate_external_boundaries(
    cfg_system: system_config, cfg_analysis: analysis_config, result: ValidationResult
) -> None:
    """V1 to V23: the external-boundary layer, the outfall decisions, the per-outfall water level and the DEM depths.

    One pass, every offender of each kind in one issue. The pass reads the layer, the SWMM model, the weather file
    and the DEM; a missing input becomes its own issue and the checks that do not need it still run. It prints the
    distance of each matched outfall to its record's line, the snapped endpoints of each record, and the notice of
    ``dem_rim_resolution: full``.
    """
    from hhemt import water_level_boundary as wlb
    from hhemt.swmm_utils import converted_outfalls, node_depth_problems

    report = wlb.preflight_problems(cfg_system, cfg_analysis)
    _add_boundary_problems(result, report.problems)
    _add_boundary_problems(result, report.warnings, warnings=True)
    for line in report.lines:
        print(f"[external boundaries] {line}", flush=True)
    _validate_open_water_outfalls(cfg_system, cfg_analysis, result)

    converted = converted_outfalls(cfg_system, cfg_analysis)
    if not converted or not Path(cfg_system.SWMM_model).is_file():
        return
    if adapter_listed(cfg_analysis, "tritonswmm"):
        _validate_converted_outfalls_are_coupled(cfg_system, cfg_analysis, converted, result)
    if cfg_analysis.dem_rim_resolution is not None and _surface_source_files_exist(cfg_system):
        problems, provisional = node_depth_problems(cfg_system, cfg_analysis)
        if provisional:
            problems = [
                wlb.Problem(
                    p.code,
                    p.field,
                    p.message + " (provisional: judged on the grid setup will write, built in memory)",
                    p.current_value,
                    p.fix_hint,
                    p.config_line,
                    p.layer_edit,
                )
                for p in problems
            ]
        _add_boundary_problems(result, problems)


def _validate_open_water_outfalls(
    cfg_system: system_config, cfg_analysis: analysis_config, result: ValidationResult
) -> None:
    """Every rule of ``swmm_open_water_outfalls`` that run entry can judge, one issue per kind with each offender named.

    The rules are ``swmm_utils.open_water_outfall_problems``, the function scenario preparation asks again against
    the scenario's exact coupling nodes. A ``driven_stage`` outfall is also asked to lie inside the TRITON grid and
    to have a ``[COORDINATES]`` row, because the solver reads the DEM cell that holds it and refuses a node it
    cannot place. Called from ``_validate_external_boundaries``, so it adds no direct callee to
    ``preflight_validate``.
    """
    from hhemt import water_level_boundary as wlb
    from hhemt.swmm_utils import driven_stage_outfalls, open_water_outfall_problems

    if not getattr(cfg_analysis, "swmm_open_water_outfalls", None):
        return
    problems = open_water_outfall_problems(cfg_system, cfg_analysis)
    _add_boundary_problems(result, problems)
    driven = driven_stage_outfalls(cfg_analysis)
    if (
        problems
        or not driven
        or not adapter_listed(cfg_analysis, "tritonswmm")  # an uncoupled system reads no TRITON grid
        or not Path(cfg_system.SWMM_model).is_file()
        or not _surface_source_files_exist(cfg_system)
    ):
        return
    from hhemt.adapters._triton_family import triton_grid_header
    from hhemt.scenario import _swmm_fold, nodes_outside_triton_grid
    from hhemt.swmm_runnable import _parse
    from hhemt.swmm_utils import _read_model_text, processed_dem_grid

    coordinates = wlb.model_coordinates(_parse(_read_model_text(Path(cfg_system.SWMM_model))))
    unplaced = [n for n in driven if _swmm_fold(n) not in coordinates]
    if unplaced:
        result.add_error(
            field="analysis.swmm_open_water_outfalls",
            message=f"driven_stage outfall(s) {unplaced} have no [COORDINATES] row in SWMM_model, so TRITON cannot "
            "place them on its grid",
            current_value=list(driven),
            fix_hint="Give each listed outfall a [COORDINATES] row",
        )
    grid, _provisional = processed_dem_grid(cfg_system)
    outside = nodes_outside_triton_grid(
        [(n, *coordinates[_swmm_fold(n)]) for n in driven if _swmm_fold(n) in coordinates], triton_grid_header(grid)
    )
    if outside:
        result.add_error(
            field="analysis.swmm_open_water_outfalls",
            message="driven_stage outfall(s) "
            + "; ".join(f"{name} ({x}, {y})" for name, x, y in outside)
            + " lie outside the TRITON grid",
            current_value=list(driven),
            fix_hint="Move the node into the DEM extent, or remove it from swmm_open_water_outfalls",
        )


def _validate_converted_outfalls_are_coupled(
    cfg_system: system_config, cfg_analysis: analysis_config, converted: tuple[str, ...], result: ValidationResult
) -> None:
    """V8: each converted outfall is a coupling candidate under ``swmm_coupling_mode`` and inside the TRITON grid."""
    from hhemt import water_level_boundary as wlb
    from hhemt.exceptions import ConfigurationError, ProcessingError
    from hhemt.scenario import (
        _swmm_fold,
        coupling_candidate_junction_coordinates,
        coupling_candidates,
        nodes_outside_triton_grid,
    )
    from hhemt.swmm_utils import processed_dem_grid

    mode = cfg_system.swmm_coupling_mode
    matched = set(wlb.matched_outfall_names(wlb.boundary_records_for(cfg_analysis, cfg_system)[0]))
    try:
        candidates = {_swmm_fold(n) for n in coupling_candidates(cfg_system, cfg_analysis=cfg_analysis)}
        junctions = coupling_candidate_junction_coordinates(cfg_system, cfg_analysis)
    except (ConfigurationError, ProcessingError, OSError):
        return  # the checks that name the cause (V4, V9, V13) report it
    from hhemt.swmm_utils import crown_rim_outfalls

    crown_f = {_swmm_fold(n) for n in crown_rim_outfalls(cfg_analysis)}
    if mode == "legacy":
        refused = [n for n in converted if n in matched or _swmm_fold(n) in crown_f]
        how = "swmm_coupling_mode is legacy, which couples the nodes that carry a FLOW inflow, and a matched outfall carries none"  # noqa: E501
        fix = "Set swmm_coupling_mode to all_junctions, or list the outfall in swmm_outfalls_to_keep"
    else:
        refused = [n for n in converted if _swmm_fold(n) not in candidates]
        how = (
            "it is not named in swmm_coupling_nodes_file"
            if mode == "list"
            else "it has no [COORDINATES] row in SWMM_model, so it is not a junction with a coordinate"
        )
        fix = "Name it in swmm_coupling_nodes_file" if mode == "list" else "Give it a [COORDINATES] row"
    if refused:
        result.add_error(
            field="system.swmm_coupling_mode",
            message=f"converted outfall(s) {refused} are not coupling candidates: {how}",
            current_value=mode,
            fix_hint=fix,
        )
    if not junctions:
        return
    grid, _provisional = processed_dem_grid(cfg_system)
    from hhemt.adapters._triton_family import triton_grid_header

    outside = nodes_outside_triton_grid(
        [(name, x, y) for name, x, y in junctions if name in converted], triton_grid_header(grid)
    )
    if outside:
        result.add_error(
            field="system.swmm_outfalls_to_couple",
            message="converted outfall(s) "
            + "; ".join(f"{name} ({x}, {y})" for name, x, y in outside)
            + " lie outside the TRITON grid",
            fix_hint="Move the node into the DEM extent, or keep the outfall in swmm_outfalls_to_keep",
        )


def _validate_units(cfg: analysis_config, result: ValidationResult):
    """Validate unit specifications are explicit and valid.

    Checks rainfall_units and water-level boundary units when applicable.
    """
    # Rainfall units validation
    if cfg.rainfall_units is None or cfg.rainfall_units.strip() == "":
        result.add_error(
            field="analysis.rainfall_units",
            message="Rainfall units must be explicitly specified",
            current_value=cfg.rainfall_units,
            fix_hint="Set rainfall_units (e.g., 'inches', 'mm', 'cm')",
        )
    else:
        # Validate against known units
        valid_rainfall_units = [
            "inches",
            "in",
            "mm",
            "millimeters",
            "cm",
            "centimeters",
        ]
        if cfg.rainfall_units.lower() not in valid_rainfall_units:
            result.add_warning(
                field="analysis.rainfall_units",
                message=f"Rainfall units '{cfg.rainfall_units}' not in standard list",
                current_value=cfg.rainfall_units,
                fix_hint=f"Consider using one of: {', '.join(valid_rainfall_units)}",
            )

    # The water-level units of the external boundary are checked in _validate_external_boundaries.


# ============================================================================
# Interactive-Output Runtime-Dependency Check
# ============================================================================


def _check_interactive_dependencies(report_cfg, result: ValidationResult) -> None:
    """Warn when interactive.enabled=True but runtime imports fail.

    Cross-field rules (CDN-with-ZIP) are enforced authoritatively in
    ``InteractiveBackendConfig._check_interactive_consistency``. This
    preflight helper is responsible only for runtime import availability;
    it does NOT duplicate cross-field rule enforcement.
    """
    if not report_cfg.interactive.enabled:
        return
    try:
        import plotly  # noqa: F401
    except ImportError:
        result.add_warning(
            field="report_config.interactive.enabled",
            message=(
                "interactive.enabled=True but `plotly` is not importable. "
                "Run `pip install -e .` to install Phase 1 deps."
            ),
        )
    try:
        import datashader  # noqa: F401
    except ImportError:
        result.add_warning(
            field="report_config.interactive.enabled",
            message=(
                "interactive.enabled=True but `datashader` is not importable. "
                "per_sim_peak_flood_depth above the cell-count threshold "
                "will fail at render time."
            ),
        )


def _check_static_backend_kaleido_available(report_cfg, result: ValidationResult) -> None:
    # Error when static_backend='plotly' but kaleido is not importable.
    #
    # Runtime kaleido availability is the load-bearing precondition
    # for SVG export via fig.write_image(engine='kaleido'). cfg-load-time
    # type validation (Pydantic Literal) cannot catch import failures;
    # this preflight check is the runtime gate that fires before any
    # render attempt.
    #
    # Per Decision 3.3D + Decision 4, cfg_report.interactive.static_backend
    # defaults to 'plotly'. kaleido is now a core dependency, so this check
    # primarily guards an incomplete/corrupted install (kaleido missing) or a
    # kaleido v1+ that slipped past the core `<1.0` pin — surfacing a
    # developer-actionable reinstall hint at preflight rather than a cryptic
    # Plotly stack at render time.
    if report_cfg.interactive.static_backend != "plotly":
        return
    try:
        import kaleido  # noqa: F401
    except ImportError:
        result.add_error(
            field="report_config.interactive.static_backend",
            message=(
                "static_backend='plotly' requires kaleido, but kaleido is not importable in the current environment."
            ),
            current_value="plotly",
            fix_hint=(
                "kaleido is a core dependency but is not importable — your "
                "environment is incomplete. Reinstall with `pip install -e .` "
                "(or recreate from environment.yaml). Alternatively set "
                "`report.interactive.static_backend: matplotlib` in "
                "cfg_analysis.yaml to opt out of plotly export."
            ),
        )
        return
    # Kaleido v1+ requires a separate plotly_get_chrome post-install
    # step; v0 ships with a pre-bundled renderer. Detect v1+ and error.
    kaleido_version = getattr(kaleido, "__version__", "unknown")
    if kaleido_version != "unknown" and kaleido_version.split(".")[0] != "0":
        result.add_error(
            field="report_config.interactive.static_backend",
            message=(
                f"static_backend='plotly' detected kaleido "
                f"version={kaleido_version}. Kaleido v1+ requires a "
                f"separate Chrome runtime via plotly_get_chrome; the "
                f"core kaleido<1.0 pin ships a "
                f"pre-bundled renderer."
            ),
            current_value=kaleido_version,
            fix_hint=(
                "Reinstall to honor the core kaleido<1.0 pin: "
                "`pip install -e .`. "
                "Or follow the Kaleido v1+ post-install instructions "
                "for plotly_get_chrome."
            ),
        )


def _validate_setup_mem_sizing(
    cfg_system: system_config,
    cfg_analysis: analysis_config,
    result: ValidationResult,
):
    """Warn when hpc_mem_allocation_for_setup_mb is under-sized for the smallest
    target_dem_resolution across master + sensitivity overlays + per-member
    YAMLs. Empirical peak parent-process RSS at 0.35 m DEM is ~5.15 GB; an 8 GB
    threshold gives a guard band without preventing user override.
    """
    setup_mem_mb = cfg_analysis.hpc_mem_allocation_for_setup_mb
    if setup_mem_mb >= 8000:
        return

    candidate_resolutions: list[float] = []
    master_res = getattr(cfg_system, "target_dem_resolution", None)
    if master_res is not None:
        candidate_resolutions.append(float(master_res))

    if cfg_analysis.toggle_sensitivity_analysis and cfg_analysis.sensitivity_analysis:
        member_csv = Path(cfg_analysis.sensitivity_analysis)
        if member_csv.is_file():
            try:
                import pandas as pd

                if member_csv.suffix.lower() in {".xlsx", ".xls"}:
                    df = pd.read_excel(member_csv)
                else:
                    df = pd.read_csv(member_csv)
            except Exception:
                df = None
            if df is not None:
                if "system.target_dem_resolution" in df.columns:
                    for val in df["system.target_dem_resolution"].dropna().tolist():
                        try:
                            candidate_resolutions.append(float(val))
                        except (TypeError, ValueError):
                            continue
                if "system_config_yaml" in df.columns:
                    from hhemt.bundle._sheet import load_member_system_config

                    seen: set[Path] = set()
                    for cell in df["system_config_yaml"].dropna().tolist():
                        yaml_path = Path(str(cell).strip())
                        if not yaml_path.is_file() or yaml_path in seen:
                            continue
                        seen.add(yaml_path)
                        try:
                            loaded = load_member_system_config(yaml_path)
                        except Exception:
                            continue
                        loaded_res = getattr(loaded, "target_dem_resolution", None)
                        if loaded_res is not None:
                            candidate_resolutions.append(float(loaded_res))

    if not candidate_resolutions:
        return
    min_res = min(candidate_resolutions)
    if min_res <= 0.5:
        result.add_warning(
            field="analysis.hpc_mem_allocation_for_setup_mb",
            message=(
                f"hpc_mem_allocation_for_setup_mb={setup_mem_mb} MB may be "
                f"under-sized: at least one target_dem_resolution={min_res} m "
                f"is <= 0.5 m. Empirical peak parent-process RSS at 0.35 m DEM "
                f"is ~5.15 GB; 8 GB threshold gives a guard band."
            ),
            current_value=setup_mem_mb,
            fix_hint="Increase hpc_mem_allocation_for_setup_mb to >= 8000 (default 12000).",
        )


_MPI_RUN_MODES = frozenset({"mpi", "hybrid"})
"""``run_mode`` values that launch more than one rank, so a partition must declare
``supports_mpi`` for them."""


def _check_partition_spec_request(
    result: ValidationResult,
    *,
    field_prefix: str,
    who: str,
    partition_name: str,
    spec: Any,
    n_omp_threads: Any,
    mem_gb_per_cpu: Any,
    run_mode: Any,
) -> None:
    """Refuse a request over the four ``PartitionSpec`` caps that bound a task's shape.

    ``max_cpus_per_task`` bounds ``n_omp_threads``; ``max_mem_mb_per_cpu`` bounds
    ``mem_gb_per_cpu`` times 1000 (the cap is in MB, the request in GB);
    ``supports_mpi: false`` refuses a ``run_mode`` of ``mpi`` or ``hybrid``;
    ``available_gpu_models`` refuses a partition whose ``gpu_hardware`` is outside the
    list. A request value of None is not checked. The caller names the request
    (``who``) and the partition, and builds the error field from ``field_prefix``.
    """
    cap = spec.max_cpus_per_task
    if cap is not None and n_omp_threads is not None and float(n_omp_threads) > cap:
        result.add_error(
            field=f"{field_prefix}.n_omp_threads",
            message=(
                f"{who}: requests n_omp_threads={float(n_omp_threads):g} on partition "
                f"'{partition_name}', exceeding its max_cpus_per_task cap of {cap}."
            ),
            current_value=n_omp_threads,
            fix_hint=(f"Reduce n_omp_threads to <= {cap} or choose a partition with a higher max_cpus_per_task."),
        )
    cap = spec.max_mem_mb_per_cpu
    if cap is not None and mem_gb_per_cpu is not None and float(mem_gb_per_cpu) * 1000 > cap:
        result.add_error(
            field=f"{field_prefix}.mem_gb_per_cpu",
            message=(
                f"{who}: requests mem_gb_per_cpu={float(mem_gb_per_cpu):g} "
                f"({float(mem_gb_per_cpu) * 1000:g} MB per CPU) on partition "
                f"'{partition_name}', exceeding its max_mem_mb_per_cpu cap of {cap} MB."
            ),
            current_value=mem_gb_per_cpu,
            fix_hint=(f"Reduce mem_gb_per_cpu to <= {cap / 1000:g} or choose a partition with a higher cap."),
        )
    if run_mode in _MPI_RUN_MODES and not spec.supports_mpi:
        result.add_error(
            field=f"{field_prefix}.run_mode",
            message=(
                f"{who}: run_mode '{run_mode}' launches multiple ranks, and partition "
                f"'{partition_name}' does not declare supports_mpi: true."
            ),
            current_value=run_mode,
            fix_hint=(
                f"Set supports_mpi: true on partition '{partition_name}' in hpc_system_config "
                f"if multi-rank jobs run there, or choose a partition that supports MPI."
            ),
        )
    models = spec.available_gpu_models
    hardware = spec.gpu_hardware
    if models is not None and hardware is not None and hardware not in models:
        result.add_error(
            field=f"hpc_system.partitions.{partition_name}.gpu_hardware",
            message=(
                f"{who}: partition '{partition_name}' names gpu_hardware '{hardware}', "
                f"which is outside its available_gpu_models list {sorted(models)}."
            ),
            current_value=hardware,
            fix_hint=(f"Set gpu_hardware to one of {sorted(models)} or add '{hardware}' to available_gpu_models."),
        )


def _validate_partition_spec_caps_for_analysis(
    cfg_analysis: analysis_config,
    cfg_hpc_system: Any | None,
    result: ValidationResult,
) -> None:
    """Check the analysis's own request against the ensemble partition's ``PartitionSpec`` caps.

    A plain analysis (and the base values a sensitivity table's rows inherit) carries
    ``n_omp_threads``, ``mem_gb_per_cpu`` and ``run_mode`` that the cap check on
    sensitivity-table rows never sees. No-op unless a ``cfg_hpc_system`` is supplied
    and the analysis names an ensemble partition (``hpc_ensemble_partition``), so a
    run without an HPC profile is unchanged.
    """
    if cfg_hpc_system is None:
        return
    partition_name = cfg_analysis.hpc_ensemble_partition
    if partition_name is None:
        return
    spec = cfg_hpc_system.partitions.get(partition_name)
    if spec is None:
        return  # an undeclared partition is reported by the partition checks above
    _check_partition_spec_request(
        result,
        field_prefix="analysis",
        who="analysis",
        partition_name=partition_name,
        spec=spec,
        n_omp_threads=cfg_analysis.n_omp_threads,
        mem_gb_per_cpu=cfg_analysis.mem_gb_per_cpu,
        run_mode=cfg_analysis.run_mode,
    )


def _validate_per_member_row_caps(
    cfg_analysis: analysis_config,
    cfg_hpc_system: Any | None,
    result: ValidationResult,
) -> None:
    """Per-``(member_id, resource-column)`` partition-cap scanner (reproducibility C8, ADR-10).

    Generalizes the master-level per-partition runtime cap check (the batch_job /
    1_job_many_srun_tasks bounds in ``validate_analysis_config``) to EACH sensitivity
    row: resolve the row's target partition (its ``hpc.partition`` /
    ``analysis.hpc_ensemble_partition`` overlay column when present, else
    ``cfg_analysis.hpc_ensemble_partition``), then check each requested resource
    column in the row against THAT partition's ``PartitionSpec`` caps. Emits one
    ``ValidationIssue`` per ``(member_id, column)`` that exceeds its cap — the reprex
    "problem pair" surface consumed by ``hhemt.bundle._reprex.reprex`` when a bundle
    is re-aimed at a target HPC profile.

    No-op unless sensitivity analysis is on AND a ``cfg_hpc_system`` is supplied AND
    the sensitivity CSV is readable (mirrors ``_validate_per_member_system_configs``
    gating; a relative/absent/unreadable CSV path silently returns — the reprex
    caller rebases the CSV onto the bundle root before invoking preflight).
    """
    if cfg_hpc_system is None:
        return
    if not cfg_analysis.toggle_sensitivity_analysis:
        return
    sensitivity_csv = cfg_analysis.sensitivity_analysis
    if sensitivity_csv is None:
        return
    sensitivity_csv = Path(sensitivity_csv)
    if not sensitivity_csv.is_file():
        return

    import pandas as pd

    try:
        df = _read_sensitivity_file(sensitivity_csv, getattr(cfg_analysis, "analysis_dir", None))
    except Exception:
        return

    # Candidate column spellings -> the PartitionSpec cap attribute they bound. A row
    # may spell a resource bare ("n_gpus") or prefixed ("analysis.n_gpus"/"hpc.n_gpus")
    # per the sensitivity-CSV column-prefix convention (Gotcha 54); the first present
    # candidate wins.
    _resource_caps = [
        (("n_gpus", "analysis.n_gpus", "hpc.n_gpus"), "max_gpu", "GPUs"),
        (("n_nodes", "hpc_total_nodes", "analysis.n_nodes", "hpc.n_nodes"), "max_nodes", "nodes"),
        (
            (
                "hpc_time_min_per_sim",
                "hpc_total_job_duration_min",
                "runtime_min",
                "analysis.hpc_time_min_per_sim",
                "hpc.runtime_min",
            ),
            "max_runtime",
            "runtime (min)",
        ),
        (("mem_mb", "hpc_mem_allocation_for_setup_mb", "hpc.mem_mb"), "max_mem_mb", "memory (MB)"),
    ]
    partition_cols = [c for c in df.columns if c in ("hpc.partition", "analysis.hpc_ensemble_partition")]

    for member_id, row in df.iterrows():
        member_id_str = str(member_id)
        # Resolve the row's target partition: an overlay column wins, else the
        # analysis-config default ensemble partition (the re-aimed target profile).
        partition_name = None
        for pc in partition_cols:
            val = row.get(pc)
            if not pd.isna(val) and str(val).strip():
                partition_name = str(val).strip()
                break
        if partition_name is None:
            partition_name = cfg_analysis.hpc_ensemble_partition
        if partition_name is None:
            continue
        spec = cfg_hpc_system.partitions.get(partition_name)
        if spec is None:
            result.add_error(
                field=f"sensitivity_analysis.row[{member_id_str}].hpc.partition",
                message=(
                    f"member_id={member_id_str}: target partition '{partition_name}' is not "
                    f"declared in the target hpc_system_config partitions block."
                ),
                current_value=partition_name,
                fix_hint=(f"Choose a declared partition: {sorted(cfg_hpc_system.partitions)}."),
            )
            continue
        for candidates, cap_attr, label in _resource_caps:
            col = next((c for c in candidates if c in df.columns), None)
            if col is None:
                continue
            raw = row.get(col)
            if pd.isna(raw):
                continue
            try:
                requested = float(raw)
            except (TypeError, ValueError):
                continue
            cap = getattr(spec, cap_attr, None)
            if cap is not None and requested > cap:
                result.add_error(
                    field=f"sensitivity_analysis.row[{member_id_str}].{col}",
                    message=(
                        f"member_id={member_id_str}: requests {label}={requested:g} on partition "
                        f"'{partition_name}', exceeding its cap of {cap}."
                    ),
                    current_value=requested,
                    fix_hint=(f"Reduce {col} to <= {cap} or choose a partition with a higher {cap_attr} cap."),
                )

        # The four PartitionSpec caps that bound a task's shape. A row that omits a
        # column inherits the analysis's own value, so the row is checked against ITS
        # partition with the value it will actually run with.
        def _row_value(row: Any, candidates: tuple[str, ...], fallback: Any) -> Any:
            for c in candidates:
                if c in df.columns:
                    v = row.get(c)
                    if not pd.isna(v) and str(v).strip() != "":
                        return v
            return fallback

        _check_partition_spec_request(
            result,
            field_prefix=f"sensitivity_analysis.row[{member_id_str}]",
            who=f"member_id={member_id_str}",
            partition_name=partition_name,
            spec=spec,
            n_omp_threads=_row_value(row, ("n_omp_threads", "analysis.n_omp_threads"), cfg_analysis.n_omp_threads),
            mem_gb_per_cpu=_row_value(row, ("mem_gb_per_cpu", "analysis.mem_gb_per_cpu"), cfg_analysis.mem_gb_per_cpu),
            run_mode=str(_row_value(row, ("run_mode", "analysis.run_mode"), cfg_analysis.run_mode)),
        )


_LABELS_PATH = Path("/.singularity.d/labels.json")
"""In-image discriminator: Apptainer bakes this file into the rootfs at build (metadata.go:263),
so it exists under every ``apptainer exec`` form and never on a host. A PRIVATE module attribute
so tests can monkeypatch the seam; deliberately NOT an environment variable (an env var is a
runtime override surface, i.e. a fallback -- [Q331])."""

_UNSUBSTITUTED_STAMP = "$Format:%H$"
"""What ``HHEMT_SHA`` reads in a checkout (git substitutes it only in ``git archive`` output,
per ``.gitattributes`` ``export-subst``)."""


@dataclass(frozen=True)
class RunningIdentity:
    """Which hhemt commit this process is running, and in what kind of tree.

    ``shape`` is one of ``"image"`` (inside a SIF: ``/.singularity.d/labels.json`` exists),
    ``"checkout"`` (``{root}/.git`` exists) or ``"archive"`` (a host-side ``git archive``).
    ``dirty`` is meaningful for a checkout only (an archive or image is an exact commit)."""

    sha: str
    shape: str
    dirty: bool


def _toolkit_root() -> Path | None:
    """The toolkit ROOT, proven by the layout markers around the installed package.

    Returns None when the markers do not hold, and None IS the answer rather than a
    fallback. This function used to answer ``_toolkit_source_dir().resolve().parents[2]``
    -- a DEPTH assumption that any package laid three levels below ANY git repository
    satisfies. A vendored copy, a package unpacked into a monorepo, or a wheel dropped
    inside a project tree therefore inherited THAT repository's HEAD as the toolkit's
    identity, and ``running_identity`` reported shape ``"checkout"`` for a tree that is
    not this toolkit's, which disables the ``hhemt_sha`` gate on whatever repository the
    package happens to be nested in.

    The markers are the ones ``hhemt.suite.resolved_tree()`` tests for, widened by the one
    a foreign tree cannot supply by copying a package in: the package sits at
    ``{root}/src/hhemt``, and ``{root}/pyproject.toml`` NAMES this project. All three hold
    in a source checkout, in a ``git archive`` staging tree, and in the SIF
    (``/opt/hhemt-src``), which are the three shapes ``running_identity`` classifies.

    NEVER ``git rev-parse --show-toplevel``: that honours ``GIT_DIR`` and would classify a
    ``.git``-less archive as a checkout of whatever repository the environment names
    (measured: a host clone's sha reported from inside an image)."""
    import tomllib

    from hhemt.bundle._emit import _toolkit_source_dir

    bundle_dir = _toolkit_source_dir().resolve()
    package_dir = bundle_dir.parent
    src_dir = package_dir.parent
    if src_dir.name != "src":
        return None
    if package_dir.name != "hhemt" or not (package_dir / "__init__.py").is_file():
        return None
    root = src_dir.parent
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return None
    try:
        declared = tomllib.loads(pyproject.read_text())
    except (OSError, ValueError):
        # An unreadable or malformed pyproject is an ABSENT marker, not an error: the
        # question this function answers is "is this tree provably the toolkit's", and a
        # file it cannot read proves nothing either way.
        return None
    project = declared.get("project")
    if not isinstance(project, dict) or project.get("name") != "hhemt":
        return None
    return root


def running_identity() -> RunningIdentity:
    """The ONE source of the running toolkit's commit, chosen by the tree's own evidence.

    Exactly one rule applies, selected by filesystem tests only (no git command decides a
    row); every state the rules do not name is a refusal. There is no fallback chain.

      1. image    -- ``_LABELS_PATH`` exists: the sha is ``{root}/HHEMT_SHA`` (git wrote it at
                     ``git archive``; the recipe's %post asserted it and copied it into the
                     ``org.hhemt.hhemt_sha`` label). Refuse if the file is unsubstituted, if
                     the label disagrees, or if a ``.git`` is present under the root (a bind
                     over the image's source is an unspecified configuration).
      2. checkout -- ``{root}/.git`` exists (a file in a linked worktree): the sha is
                     ``git rev-parse HEAD``; ``HHEMT_SHA`` MUST be unsubstituted; ``dirty`` is
                     ``git status --porcelain --untracked-files=no`` non-empty.
      3. archive  -- neither, and ``HHEMT_SHA`` is 40-hex: a host-side ``git archive``.
      4. refuse   -- anything else (a wheel, a bare copy): no identity.

    Raises ``ConfigurationError(field="hhemt_sha")`` on every refusal.
    """
    import json
    import subprocess

    from hhemt.sif.pins import is_full_sha

    root = _toolkit_root()
    if root is None:
        # The ABSENT arm, and it is refused rather than degraded: with no proven root there
        # is no HHEMT_SHA to read, no .git to interrogate and no SIF to label, so every
        # shape test below would be a test against an arbitrary directory.
        raise ConfigurationError(
            field="hhemt_sha",
            message=(
                "the running toolkit has no resolvable root: the installed package is not laid out as "
                "{root}/src/hhemt under a pyproject.toml naming this project — a wheel install, a bare "
                "copy, or a package placed inside another repository. `pip install -e` a clone at "
                "analysis_config.hhemt_sha, or run inside the SIF"
            ),
        )
    stamp_path = root / "HHEMT_SHA"
    stamp = stamp_path.read_text().strip() if stamp_path.is_file() else None
    git_dir = root / ".git"

    if _LABELS_PATH.exists():
        if git_dir.exists():
            raise ConfigurationError(
                field="hhemt_sha",
                message=(
                    f"toolkit root {root} inside a container carries a git tree — a bind over the "
                    "image's source is an unspecified configuration"
                ),
            )
        if stamp is None or stamp == _UNSUBSTITUTED_STAMP or not is_full_sha(stamp):
            raise ConfigurationError(
                field="hhemt_sha",
                message=(
                    f"{stamp_path} is {stamp!r}: the staged tree was not produced by git archive, so the "
                    "image carries no toolkit identity"
                ),
            )
        try:
            labels = json.loads(_LABELS_PATH.read_text()) or {}
        except (OSError, ValueError) as exc:
            raise ConfigurationError(
                field="hhemt_sha", message=f"{_LABELS_PATH} unreadable inside the image: {exc}"
            ) from exc
        label = labels.get("org.hhemt.hhemt_sha")
        if label != stamp:
            raise ConfigurationError(
                field="hhemt_sha",
                message=(
                    f"image label org.hhemt.hhemt_sha={label!r} != staged source {stamp[:12]} — a bind or a "
                    "rebuilt rootfs replaced the image's source"
                ),
            )
        return RunningIdentity(sha=stamp, shape="image", dirty=False)

    if git_dir.exists():
        if stamp is not None and stamp != _UNSUBSTITUTED_STAMP:
            raise ConfigurationError(
                field="hhemt_sha",
                message=(
                    f"{stamp_path} is substituted ({stamp[:12]}) inside a git checkout — an archive file "
                    "copied into a checkout is a mixed shape"
                ),
            )
        try:
            sha = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            ).stdout.strip()
            porcelain = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            raise ConfigurationError(
                field="hhemt_sha", message=f"git cannot read the checkout at {root}: {exc}"
            ) from exc
        if not is_full_sha(sha):
            raise ConfigurationError(field="hhemt_sha", message=f"git rev-parse HEAD at {root} returned {sha!r}")
        return RunningIdentity(sha=sha, shape="checkout", dirty=bool(porcelain))

    if stamp is not None and is_full_sha(stamp):
        return RunningIdentity(sha=stamp, shape="archive", dirty=False)

    raise ConfigurationError(
        field="hhemt_sha",
        message=(
            f"the running toolkit at {root} has no identity: not a git checkout, not a git archive, not an "
            "image (a wheel install or a bare copy) — `pip install -e` a clone at analysis_config.hhemt_sha "
            "or run inside the SIF"
        ),
    )


def _validate_container_config(
    cfg_analysis, cfg_hpc_system, result: "ValidationResult", cfg_system=None, *, build_sifs: bool = False
) -> None:
    """ADR-1 preflight (R10): container mode requires a resolvable ContainerSpec.

    Accumulates into the shared ValidationResult (the established preflight
    convention) rather than raising directly, so a container-config error is
    reported alongside any co-occurring config errors via raise_if_invalid().
    Reads the container block via getattr (no config.hpc_system import — the
    deliberate Any-typed decoupling at validation.py:876). No-op in native mode.
    """
    if getattr(cfg_analysis, "execution_environment", "native") != "container":
        return
    cspec = getattr(cfg_hpc_system, "container", None)
    if cspec is None:
        result.add_error(
            field="execution_environment",
            message=(
                "execution_environment='container' but no hpc_system_config.container "
                "block is declared. Add a `container:` block (sif_root, gpu_flag, ...) to "
                "the hpc_system_config, or set execution_environment='native'."
            ),
            fix_hint="Declare hpc_system_config.container or set execution_environment='native'.",
        )
        return
    # SIF quest (ADR-21): every image check lives in hhemt.sif.preflight — ONE check per required
    # partition, keyed on the identity recomputed from config (never a pointer field).
    from hhemt.sif.preflight import validate_container_images

    validate_container_images(cfg_analysis, cfg_hpc_system, cfg_system, result, build_sifs=build_sifs)


# ============================================================================
# Combined Preflight Validation
# ============================================================================


def _validate_coupling_exchange_flow(
    cfg_system: system_config, cfg_analysis: analysis_config, result: ValidationResult
):
    """Refuse ``toggle_coupling_exchange_flow`` on a system whose coupled model is off.

    The exchange flux is decoded from the side-file only TRITON-SWMM writes, so with the coupled
    model off the analysis line could never produce a variable; a silent no-op would let a run
    finish without the series the analysis was configured to carry.
    """
    if cfg_analysis.toggle_coupling_exchange_flow and not adapter_listed(cfg_analysis, "tritonswmm"):
        result.add_error(
            field="analysis.toggle_coupling_exchange_flow",
            message=(
                "toggle_coupling_exchange_flow requires the coupled model: tritonswmm is not listed in adapter_keys"
            ),
            current_value=True,
            fix_hint="Add tritonswmm to adapter_keys, or set toggle_coupling_exchange_flow=False",
        )


def _validate_coupling_diagnostics(cfg_system: system_config, cfg_analysis: analysis_config, result: ValidationResult):
    """Refuse a coupling-diagnostics or coupling-step setting on a system whose coupled model is off, and a links file
    that does not exist.

    The captures and the T3 keys (``swmm_coupling_interval``, ``swmm_coupling_lag``) act on the SWMM coupling block,
    which a TRITON-only or SWMM-only system never runs, and the toolkit writes their cfg lines into the coupled cfg
    only. Left unrefused, the setting would be a silent no-op and the run would finish without the files or the
    changed coupling the analysis was configured to produce. A ``swmm_diagnostic_links`` value other than ``ALL``
    names a file the solver reads from its own working directory; a missing file makes the solver record no link
    and say nothing, so it is refused here, where the run has not yet spent an allocation.

    Read with ``getattr``: ``preflight_validate`` also receives stand-in configs that predate the fields, and an
    absent field is the default, which no check applies to.
    """
    settings = {option.field: departs_from_default(cfg_analysis, option) for option in SOLVER_OPTIONS}
    # A SWMM option and no TRITON cfg key, so it has no SOLVER_OPTIONS row.
    settings["swmm_surcharge_method"] = getattr(cfg_analysis, "swmm_surcharge_method", "auto") in ("EXTRAN", "SLOT")
    settings["swmm_head_tolerance_m"] = getattr(cfg_analysis, "swmm_head_tolerance_m", None) is not None
    settings["require_launch_provenance"] = bool(getattr(cfg_analysis, "require_launch_provenance", False))
    settings["swmm_allow_ungraded_coupling_interval"] = bool(
        getattr(cfg_analysis, "swmm_allow_ungraded_coupling_interval", False)
    )
    if not adapter_listed(cfg_analysis, "tritonswmm"):
        for name, is_set in settings.items():
            if is_set:
                result.add_error(
                    field=f"analysis.{name}",
                    message=f"{name} requires the coupled model: tritonswmm is not listed in adapter_keys",
                    current_value=getattr(cfg_analysis, name),
                    fix_hint=f"Add tritonswmm to adapter_keys, or return {name} to its default",
                )
    interval = getattr(cfg_analysis, "swmm_coupling_interval", 1)
    model_text = ""
    model_path = getattr(cfg_system, "SWMM_model", None)
    if model_path:
        try:
            model_text = Path(model_path).read_text(errors="replace")
        except OSError:
            model_text = ""
    from hhemt.exceptions import ProcessingError
    from hhemt.swmm_utils import (
        SLOT_ONLY_FIELDS,
        selected_surcharge_method,
        slot_above_interval_1_message,
        slot_only_message,
    )

    try:
        method = selected_surcharge_method(cfg_analysis, model_text)
    except ProcessingError:
        # A section header SWMM refuses: swmm_model_problems reports it as its own error row.
        method = None
    if method == "SLOT" and interval != 1:
        if getattr(cfg_analysis, "swmm_allow_ungraded_coupling_interval", False):
            result.add_warning(
                field="analysis.swmm_allow_ungraded_coupling_interval",
                message=f"SURCHARGE_METHOD SLOT runs with swmm_coupling_interval={interval}: the results carry the "
                "status 'ungraded coupling interval'",
                current_value=True,
                fix_hint="Set swmm_coupling_interval to 1",
            )
        else:
            result.add_error(
                field="analysis.swmm_surcharge_method",
                message=slot_above_interval_1_message(interval),
                current_value="SLOT",
                fix_hint=(
                    "Set swmm_coupling_interval to 1 or use EXTRAN, and set swmm_surcharge_method to EXTRAN "
                    "if the model file names SLOT"
                ),
            )
    if method == "EXTRAN":
        if interval != 1 and adapter_listed(cfg_analysis, "tritonswmm"):
            result.add_warning(
                field="analysis.swmm_coupling_interval",
                message=f"SURCHARGE_METHOD EXTRAN with swmm_coupling_interval={interval}: EXTRAN above coupling "
                "interval 1 loses 3.4 to 5.9 percent",
                current_value=interval,
                fix_hint="Set swmm_coupling_interval to 1",
            )
        for name in SLOT_ONLY_FIELDS:
            if getattr(cfg_analysis, name, 0):
                result.add_error(
                    field=f"analysis.{name}",
                    message=slot_only_message(name),
                    current_value=1,
                    fix_hint=f"Set swmm_surcharge_method to SLOT, or set {name}=0",
                )
    if getattr(cfg_analysis, "swmm_node_volume_exact", 0) != 0:
        # The exact node update needs forced ponding and its own rule at the rim.
        for name in ("swmm_stock_ponding", "swmm_test_ponded_state_consistent", "swmm_test_store_drop_booked"):
            if getattr(cfg_analysis, name, False):
                result.add_error(
                    field="analysis.swmm_node_volume_exact",
                    message=f"swmm_node_volume_exact is refused by the solver with {name} set",
                    current_value=1,
                    fix_hint=f"Set {name}=False, or set swmm_node_volume_exact=0",
                )
    if getattr(cfg_analysis, "swmm_diagnostic_exchange_hold", False):
        # The solver refuses the capture with a coupling interval other than 1 or a lag, so the refusal is made
        # here, before an allocation is spent.
        for name, is_set in (
            ("swmm_coupling_interval", getattr(cfg_analysis, "swmm_coupling_interval", 1) != 1),
            ("swmm_coupling_lag", getattr(cfg_analysis, "swmm_coupling_lag", 0) != 0),
        ):
            if is_set:
                result.add_error(
                    field="analysis.swmm_diagnostic_exchange_hold",
                    message=f"swmm_diagnostic_exchange_hold is refused by the solver with {name} set: "
                    f"{name}={getattr(cfg_analysis, name)}",
                    current_value=True,
                    fix_hint=f"Return {name} to its default, or set swmm_diagnostic_exchange_hold=False",
                )
    if getattr(cfg_analysis, "swmm_exchange_end_of_step", 0) != 0:
        # The solver refuses the end-of-step exchange with a coupling interval above 1, a lag, sub-steps, the head
        # cap and a start from a checkpoint, so the refusal is made here, before an allocation is spent. A restart
        # lacks the last level change, exchange, step length, area and pipe reaction the rule needs.
        for name, default in (
            ("swmm_coupling_interval", 1),
            ("swmm_coupling_lag", 0),
            ("swmm_substep", False),
            ("swmm_flood_head_cap", 0),
            ("hpc_restart_times_simulate", 0),
        ):
            value = interval if name == "swmm_coupling_interval" else getattr(cfg_analysis, name, default)
            if value == default:
                continue
            # The default of hpc_restart_times_simulate is 2, which is refused, so its remedy names 0.
            remedy = f"Return {name} to its default"
            if name == "hpc_restart_times_simulate":
                remedy = f"Set {name}=0"
            result.add_error(
                field="analysis.swmm_exchange_end_of_step",
                message=f"swmm_exchange_end_of_step is refused by the solver with {name} set: {name}={value}",
                current_value=1,
                fix_hint=f"{remedy}, or set swmm_exchange_end_of_step=0",
            )
    if getattr(cfg_analysis, "swmm_flood_head_cap", 0) != 0:
        result.add_warning(
            field="analysis.swmm_flood_head_cap",
            message=(
                "swmm_flood_head_cap needs a solver that carries the switch. The solver fork's develop branch "
                "does not carry it. Scenario preparation refuses a native build that does not read the key. "
                "It also refuses every container run that sets the field"
            ),
            current_value=cfg_analysis.swmm_flood_head_cap,
            fix_hint="Set swmm_flood_head_cap=0, or use a native build from a branch that carries the switch",
        )
        # Each of these sets the rule at the rim, books the coupled exchange as flooding, or moves the head to
        # another step than the limit, so the solver refuses the pair. The solver's other refused test switches
        # have no analysis field.
        for name, default in (
            ("swmm_stock_ponding", False),
            ("swmm_test_ponded_state_consistent", False),
            ("swmm_test_store_drop_booked", False),
            ("swmm_book_surface_flood", False),
            ("swmm_coupling_lag", 0),
        ):
            value = getattr(cfg_analysis, name, default)
            if value != default:
                result.add_error(
                    field="analysis.swmm_flood_head_cap",
                    message=f"swmm_flood_head_cap is refused by the solver with {name} set: {name}={value}",
                    current_value=cfg_analysis.swmm_flood_head_cap,
                    fix_hint=f"Return {name} to its default, or set swmm_flood_head_cap=0",
                )
    if getattr(cfg_analysis, "test_print_step_shared", False) and getattr(cfg_analysis, "TRITON_fixed_timestep", False):
        # The solver computes no step length under a fixed step, so it refuses the pair.
        result.add_error(
            field="analysis.test_print_step_shared",
            message="test_print_step_shared is refused by the solver with TRITON_fixed_timestep set",
            current_value=True,
            fix_hint="Set TRITON_fixed_timestep=False, or set test_print_step_shared=False",
        )
    if getattr(cfg_analysis, "require_launch_provenance", False) and not getattr(
        cfg_system, "TRITONSWMM_branch_key", None
    ):
        result.add_error(
            field="analysis.require_launch_provenance",
            message="require_launch_provenance binds a launch to the build of the pinned solver commit, and the "
            "system config sets no TRITONSWMM_branch_key",
            current_value=True,
            fix_hint="Set TRITONSWMM_branch_key in the system config, or set require_launch_provenance=False",
        )
    links = getattr(cfg_analysis, "swmm_diagnostic_links", None)
    if links is not None and links != "ALL" and not Path(links).is_file():
        result.add_error(
            field="analysis.swmm_diagnostic_links",
            message=f"swmm_diagnostic_links names a file that does not exist: {links}",
            current_value=links,
            fix_hint="Correct the path to an existing file of link names, or set swmm_diagnostic_links to ALL",
        )
    trace = getattr(cfg_analysis, "swmm_diagnostic_node_trace", None)
    if trace is not None and not Path(trace).is_file():
        result.add_error(
            field="analysis.swmm_diagnostic_node_trace",
            message=f"swmm_diagnostic_node_trace names a file that does not exist: {trace}",
            current_value=trace,
            fix_hint="Correct the path to an existing file of node names, or leave swmm_diagnostic_node_trace unset",
        )


def _routing_step_s(inp_path: Path) -> float | None:
    """The ``ROUTING_STEP`` of a SWMM ``.inp`` in seconds: the model's own, else SWMM's default of 20.

    Read the way SWMM reads the option (``project.c``, case ``ROUTE_STEP``): the key matches by case-insensitive
    prefix; a value that parses as a number is SECONDS and any other is ``h:mm:ss`` or ``h:mm``; the last declaring
    line of an ``[OPTIONS]`` section wins. A bare ``45`` is therefore 45 seconds, where ``REPORT_STEP`` would read it
    as hours. Returns None when the file cannot be read or the value is in neither form, so the caller skips a
    judgement it cannot make and leaves the model's own load to report the defect.
    """
    try:
        lines = Path(inp_path).read_text(errors="replace").splitlines()
    except OSError:
        return None
    in_options = False
    value = None
    for line in lines:
        stripped = line.split(";", 1)[0].strip()
        if not stripped:
            continue
        if stripped.startswith("["):
            in_options = stripped.upper().startswith("[OPTION")
            continue
        tokens = stripped.split()
        if in_options and len(tokens) > 1 and tokens[0].upper().startswith("ROUTING_STEP"):
            value = tokens[1]
    if value is None:
        return 20.0
    try:
        return float(value)
    except ValueError:
        pass
    parts = value.split(":")
    try:
        numbers = [float(p) for p in parts]
    except ValueError:
        return None
    if len(numbers) == 3:
        return numbers[0] * 3600.0 + numbers[1] * 60.0 + numbers[2]
    if len(numbers) == 2:
        return numbers[0] * 3600.0 + numbers[1] * 60.0
    return None


def _validate_swmm_report_step(cfg_system: system_config, cfg_analysis: analysis_config, result: ValidationResult):
    """Refuse ``swmm_report_step_s`` on a system whose coupled model is off, or below the model's ROUTING_STEP.

    SWMM stops at validation with an error when its report step is below its routing step, which for a coupled run
    is after the allocation has started. The field is the report step of the COUPLED model, so with that model off it
    could only be a silent no-op. An unset field is never judged: the default is today's reporting step, which this
    check has never refused.
    """
    step = getattr(cfg_analysis, "swmm_report_step_s", None)
    if step is None:
        return
    if not adapter_listed(cfg_analysis, "tritonswmm"):
        result.add_error(
            field="analysis.swmm_report_step_s",
            message="swmm_report_step_s requires the coupled model: tritonswmm is not listed in adapter_keys",
            current_value=step,
            fix_hint="Add tritonswmm to adapter_keys, or leave swmm_report_step_s unset",
        )
        return
    model = getattr(cfg_system, "SWMM_model", None)
    if model is None:
        return
    routing = _routing_step_s(Path(model))
    if routing is not None and step < routing:
        result.add_error(
            field="analysis.swmm_report_step_s",
            message=(
                f"swmm_report_step_s is {step} s, below the ROUTING_STEP of {model}, {routing:g} s; SWMM stops "
                "with an error when its report step is below its routing step"
            ),
            current_value=step,
            fix_hint=f"Set swmm_report_step_s to at least {routing:g}, or lower the ROUTING_STEP of the model",
        )


def _validate_extra_c_flags(cfg_system: system_config, cfg_analysis: analysis_config, result: ValidationResult):
    """Refuse ``TRITONSWMM_extra_c_flags`` under a container run, and on a system whose coupled model is off.

    A container run compiles nothing (the image carries the binary), and the TRITON-SWMM compile that takes the
    flags does not run when the coupled model is off. A non-empty value in either case is a flag the solver was never
    built with, recorded in the bundle as if it had been, so a reader would believe the build was optimised.
    """
    flags = getattr(cfg_system, "TRITONSWMM_extra_c_flags", "")
    if not flags:
        return
    if getattr(cfg_analysis, "execution_environment", "native") == "container":
        result.add_error(
            field="system.TRITONSWMM_extra_c_flags",
            message=(
                "TRITONSWMM_extra_c_flags is set but execution_environment is 'container': the image supplies "
                "the binary and nothing is compiled, so the flags would never reach the solver"
            ),
            current_value=flags,
            fix_hint="Leave TRITONSWMM_extra_c_flags empty under a container run, or use execution_environment: native",
        )
    if not adapter_listed(cfg_analysis, "tritonswmm"):
        result.add_error(
            field="system.TRITONSWMM_extra_c_flags",
            message="TRITONSWMM_extra_c_flags requires the coupled model: tritonswmm is not listed in adapter_keys",
            current_value=flags,
            fix_hint="Add tritonswmm to adapter_keys, or leave TRITONSWMM_extra_c_flags empty",
        )


def _validate_timeseries_keep(cfg_system: system_config, cfg_analysis: analysis_config, result: ValidationResult):
    """Refuse an unknown set name, or a listed variable outside the domain of every enabled model family.

    A name is admitted when ANY enabled family that writes the kind has it in its domain, because the fields are
    shared by every family of a run; the prune itself only ever removes variables that are in the domain.
    """
    from hhemt.adapters import registry
    from hhemt.timeseries_selection import DOMAIN, FAMILIES_BY_KIND, SET_NAMES, keep_setting

    # Every family a LISTED adapter belongs to is enabled; a family no listed adapter belongs to is
    # simply not enabled (ADR-4). Read through the registry so the check names no family itself and
    # tolerates any registered adapter, including a family this file has never heard of. An
    # unregistered key is skipped: the list-level refusal has already named it, and resolving it
    # here would raise instead of reporting.
    enabled_families = {
        registry.resolve_tree_family(key, descriptor.tree_family)
        for key, descriptor in _licensed_adapter_descriptors(cfg_analysis)
    }
    for kind in FAMILIES_BY_KIND:
        value = keep_setting(cfg_analysis, kind)
        if (
            value is None
            or (isinstance(value, str) and not value.strip())
            or (not isinstance(value, str) and not value)
        ):
            continue  # None, a blank string and an empty list all keep everything
        if isinstance(value, str):
            value = value.strip()
        families = [f for f in FAMILIES_BY_KIND[kind] if f in enabled_families]
        domain = sorted({v for f in families for v in DOMAIN[(kind, f)]})
        field = f"analysis.timeseries_keep_{kind}"
        if isinstance(value, str):
            if value not in SET_NAMES:
                result.add_error(
                    field=field,
                    message=f"{value!r} is not a toolkit set; the sets are {SET_NAMES}, or list names from {domain}",
                    current_value=value,
                    fix_hint=f"Use one of {SET_NAMES} or a list drawn from {domain}",
                )
            continue
        outside = [v for v in value if v not in domain]
        if outside:
            result.add_error(
                field=field,
                message=f"{outside} are outside the domain of every enabled model family for {kind}: {domain}",
                current_value=list(value),
                fix_hint=f"List only variables from {domain}",
            )


def _validate_clear_scenario_timeseries(cfg_analysis: analysis_config, result: ValidationResult):
    """Refuse ``toggle_clear_scenario_timeseries_after_consolidation`` without the consolidation it clears after.

    With ``toggle_consolidate_timeseries`` off there is no consolidated store to hold the copy, so clearing
    would delete the only copy of the series.
    """
    if (
        cfg_analysis.toggle_clear_scenario_timeseries_after_consolidation
        and not cfg_analysis.toggle_consolidate_timeseries
    ):
        result.add_error(
            field="analysis.toggle_clear_scenario_timeseries_after_consolidation",
            message=(
                "toggle_clear_scenario_timeseries_after_consolidation requires toggle_consolidate_timeseries: "
                "without the consolidated store, clearing would delete the only copy of the time series"
            ),
            current_value=True,
            fix_hint="Set toggle_consolidate_timeseries=True, or set the clearing toggle to False",
        )


def _validate_resume_interruption_schedule(cfg: analysis_config, result: ValidationResult) -> None:
    """R6: reject a multi-resume interruption schedule under
    ``multi_sim_run_method='1_job_many_srun_tasks'``.

    That mode does not get the job-end cgroup reap that makes repeated
    per-attempt SIGKILL step teardown structurally safe; only ``batch_job``
    (a separate sbatch job per retry, brought up and reaped fresh) provides it.
    Field-local rejections (empty/duplicate/non-positive/non-increasing) are
    enforced by the ``resume_interruption_schedule`` field validator; this is the
    ONLY cross-field preflight check the schedule carries.
    """
    # getattr, not direct access: a real analysis_config always carries the field
    # (default None), but preflight_validate is also called with partial/stub configs
    # (e.g. the Phase-4 per-member-validator test's SimpleNamespace). Absent field == None
    # == harness disabled, so the R6 check is correctly skipped. Mirrors the runner's
    # arming gate, which reads the same field via getattr.
    schedule = getattr(cfg, "resume_interruption_schedule", None)
    if schedule is None:
        return
    if getattr(cfg, "multi_sim_run_method", None) == "1_job_many_srun_tasks":
        result.add_error(
            field="analysis.resume_interruption_schedule",
            message=(
                "resume_interruption_schedule is incompatible with "
                "multi_sim_run_method='1_job_many_srun_tasks': that mode does not get "
                "the job-end cgroup reap that makes repeated per-attempt step teardown "
                "structurally safe under batch_job."
            ),
            current_value=schedule,
            fix_hint=(
                "Use multi_sim_run_method='batch_job' (each retry is a separate sbatch "
                "job) or unset resume_interruption_schedule."
            ),
        )


def _declared_role_section_findings(enabled: list[tuple[str, Any]]) -> list[str]:
    """One line per SWMM section an adapter UNDER-declares for a role it reads (DR-8).

    The rule is the table's own: a role model CARRIES every section whose cell for that role is
    not ``D`` (the first character of a cell is its code, so "carried" is "not dropped"). An
    adapter that reads a role -- i.e. declares at least one section of it -- must declare every
    section that role carries; an adapter that reads no role owes nothing and is not checked,
    which is what the seam's test double relies on for the roles it does not read.

    ``enabled`` is a list of ``(key, descriptor)`` pairs so the caller decides enablement and a
    test can drive the rule with any descriptor, without registering an adapter.
    """
    findings: list[str] = []
    for key, descriptor in enabled:
        for role in SWMM_ROLES:
            declared = descriptor.translated_sections(role)
            if not declared:
                continue
            carried = {name for name, cells in SECTION_ROLE_TABLE.items() if not cells[role].startswith("D")}
            missing = sorted(carried - set(declared))
            if missing:
                findings.append(
                    f"adapter {key!r} reads the {role!r} SWMM role but does not declare "
                    f"{len(missing)} section(s) that role carries: {', '.join(missing)}"
                )
    return findings


def _validate_declared_role_sections(cfg_analysis: analysis_config, result: ValidationResult) -> None:
    """Every listed adapter must declare every section of every SWMM role it reads (DR-8).

    An adapter that under-declares passes preflight and fails at run time, after the derived
    role model has already dropped a section the solver needed, so the check belongs here. The
    selection read is the analysis's adapter list, the one derivation.
    """
    enabled = list(_licensed_adapter_descriptors(cfg_analysis))
    for finding in _declared_role_section_findings(enabled):
        result.add_error(
            field="SWMM_model",
            message=finding,
            fix_hint=(
                "declare the missing sections in the adapter's descriptor "
                "(translated_swmm_sections), or stop reading that role"
            ),
        )


def _validate_runoff_source(cfg_system: Any, cfg_analysis: analysis_config, result: ValidationResult) -> None:
    """DR-9: refuse a ``rain_on_grid`` analysis the adapters or the system config cannot serve, naming each.

    Refused: an enabled adapter whose descriptor's ``runoff_sources`` lacks ``rain_on_grid``; a coupled adapter
    whose SWMM role carries the ``SUBCATCHMENTS`` section (the SWMM subcatchments would load runoff of their own
    on top of the rainfall the solver is handed); an unset ``subcatchment_raingage_mapping``; an unset
    ``rain_on_grid_outside_rate_mm_per_hr``; a TRITON-family adapter whose ``TRITONSWMM_branch_key`` is not a full SHA
    in ``CONFIRMED_RAIN_ON_GRID_COMMITS``. The ``swmm_hydrographs`` selection needs none of these.
    """
    from hhemt.adapters import _triton_family
    from hhemt.runoff import selected_runoff_source

    if selected_runoff_source(cfg_analysis) != "rain_on_grid":
        return
    triton_family_keys: list[str] = []
    for key, descriptor in _licensed_adapter_descriptors(cfg_analysis):
        if "rain_on_grid" in descriptor.runoff_sources and _triton_family.declares(key):
            triton_family_keys.append(key)
        if "rain_on_grid" not in descriptor.runoff_sources:
            result.add_error(
                field="analysis.runoff_source",
                message=f"runoff_source is rain_on_grid but adapter {key!r} declares no rain_on_grid runoff source",
                current_value="rain_on_grid",
                fix_hint=f"set runoff_source to swmm_hydrographs, or remove {key!r} from adapter_keys",
            )
        elif descriptor.is_coupled:
            loading_roles = sorted(
                role for role, sections in descriptor.translated_swmm_sections.items() if "SUBCATCHMENTS" in sections
            )
            if loading_roles:
                result.add_error(
                    field="analysis.runoff_source",
                    message=(
                        f"runoff_source is rain_on_grid but the coupled adapter {key!r} reads the SWMM role(s) "
                        f"{loading_roles}, which carry subcatchment loading"
                    ),
                    current_value="rain_on_grid",
                    fix_hint=f"declare a role of {key!r} that drops the SUBCATCHMENTS section, or remove {key!r}",
                )
    branch_key = getattr(cfg_system, "TRITONSWMM_branch_key", None)
    if triton_family_keys and branch_key not in _triton_family.CONFIRMED_RAIN_ON_GRID_COMMITS:
        result.add_error(
            field="system.TRITONSWMM_branch_key",
            message=(
                f"runoff_source is rain_on_grid for {triton_family_keys}, which needs a TRITON commit confirmed to "
                f"read runoff_map; {branch_key!r} is not a full SHA in CONFIRMED_RAIN_ON_GRID_COMMITS"
            ),
            current_value=branch_key,
            fix_hint=(
                "set TRITONSWMM_branch_key to a full commit SHA the Rivanna confirmation test passed at, "
                "or set runoff_source to swmm_hydrographs"
            ),
        )
    if getattr(cfg_system, "subcatchment_raingage_mapping", None) is None:
        result.add_error(
            field="system.subcatchment_raingage_mapping",
            message="Required when analysis runoff_source=rain_on_grid",
            current_value=None,
            fix_hint="Set subcatchment_raingage_mapping path, or set runoff_source to swmm_hydrographs",
        )
    if getattr(cfg_system, "rain_on_grid_outside_rate_mm_per_hr", None) is None:
        result.add_error(
            field="system.rain_on_grid_outside_rate_mm_per_hr",
            message="Required when analysis runoff_source=rain_on_grid; it has no default",
            current_value=None,
            fix_hint="Set the rain rate in mm per hour for cells outside every subcatchment (0 for none)",
        )


def _validate_supplementary_inputs(cfg_system: Any, cfg_analysis: analysis_config, result: ValidationResult) -> None:
    """DR-11: refuse, for each enabled adapter's declared supplementary input, every gap in the supplied CSVs.

    Refused, naming each: a missing ``supplementary_inputs`` entry or file, a missing column, a keyed element with
    no row, a row naming no element of its SWMM section, and any blank cell.
    """
    from hhemt.supplementary_inputs import supplementary_input_findings

    for finding in supplementary_input_findings(_licensed_adapter_descriptors(cfg_analysis), cfg_system):
        result.add_error(field=finding.field, message=finding.message, fix_hint=finding.fix_hint)


def _validate_surface_held_storage(cfg_system: Any, cfg_analysis: analysis_config, result: ValidationResult) -> None:
    """Refuse a surface-storage node map that leaves a pond stored nowhere or out of the pipes' reach.

    While the map is not empty the adapter reads the terrain without storage fill, so each fill polygon's node must be
    in the map. Each mapped node needs a top inlet row.
    """
    from hhemt.surface.storage import read_storage_dispositions
    from hhemt.swmm_runnable import _fold

    for key, descriptor in _licensed_adapter_descriptors(cfg_analysis):
        field = descriptor.network_storage_moved_by
        moved = getattr(cfg_system, field, None) if field else None
        if not moved:
            continue
        stanza = getattr(cfg_system, "surface_preparation", None)
        storage = getattr(stanza, "storage", None)
        if storage is not None:
            try:
                records, _ = read_storage_dispositions(storage, horizontal_epsg=cfg_system.crs.horizontal_epsg)
            except ConfigurationError:
                records = []  # the storage preflight already reports an unreadable layer
            mapped = {_fold(name) for name in moved}
            missing = sorted({r.node_name for r in records if r.node_name and _fold(r.node_name) not in mapped})
            if missing:
                result.add_error(
                    field=f"system.{field}",
                    message="Fill polygons name nodes outside the map, whose ponds would be stored nowhere: "
                    + ", ".join(missing),
                    fix_hint="Add each node to the map, or remove its fill polygon and list the node in bypass",
                )
        configured = (getattr(cfg_system, "supplementary_inputs", None) or {}).get(key) or {}
        for declared in descriptor.supplementary_inputs:
            path = (configured.get(declared.name) or {}).get("top_inlet")
            rows: set[str] = set()
            if path is not None and Path(path).is_file():
                with Path(path).open(newline="") as handle:
                    rows = {(row.get("node") or "").strip() for row in csv.DictReader(handle, skipinitialspace=True)}
            without = sorted(set(moved) - rows)
            if without:
                result.add_error(
                    field=f"system.{field}",
                    message=f"Mapped nodes have no top inlet row: {', '.join(without)}",
                    fix_hint="Add a row for each node to the top_inlet supplementary CSV",
                )


def _licensed_adapter_descriptors(cfg_analysis: analysis_config):
    """Skip keys already refused by model selection or license validation.

    Other preflight checks must not turn an accumulated license error into a
    fail-fast registry exception, nor inspect a refused adapter.
    """
    for key in enabled_keys(cfg_analysis):
        if not registry.is_registered(key):
            continue
        try:
            descriptor = registry.descriptor(key)
        except registry.AdapterLicenseError:
            continue
        yield key, descriptor


def _validate_surface_preparation_reads(
    cfg_system: Any, cfg_analysis: analysis_config, result: ValidationResult
) -> None:
    """DR-3, DR-4 and DR-5: the surface refusals that read the source rasters, and the printed missing-cell audit.

    Every refusal is accumulated beside the other preflight errors. The mask check reads only the listed
    adapters' descriptors and the vertical check only the source entries, so both run for a descriptor-keyed
    source too. The resampling check and the audit open the source files, so they wait until every source is a
    local file that exists, and the audit also waits until this check has found nothing else to refuse.
    """
    _validate_storage_dispositions(cfg_system, cfg_analysis, result)
    stanza = getattr(cfg_system, "surface_preparation", None)
    if stanza is None:
        return
    from hhemt.surface.ingest import fill_from_descriptor, unset_vertical_message
    from hhemt.surface.missing import validate_mask_support
    from hhemt.surface.vertical import check_availability

    refused = len(result.errors)
    try:
        validate_mask_support(stanza.missing_values, [d for _key, d in _licensed_adapter_descriptors(cfg_analysis)])
    except ConfigurationError as exc:
        result.add_error(
            field="system.surface_preparation.missing_values",
            message=str(exc),
            fix_hint="Choose refuse, constant or interpolate for the cause, or drop the adapter from adapter_keys",
        )
    for index, declared in enumerate(stanza.sources):
        try:
            entry = fill_from_descriptor(declared)
        except ConfigurationError as exc:
            result.add_error(
                field=f"system.surface_preparation.sources[{index}].descriptor",
                message=str(exc),
                current_value=declared.descriptor,
                fix_hint="Name a registered descriptor and, for a descriptor with variants, descriptor_options.variant",
            )
            continue
        if entry.vertical_epsg is None:
            result.add_error(
                field=f"system.surface_preparation.sources[{index}].vertical_epsg",
                message=unset_vertical_message(entry),
                fix_hint="Set vertical_epsg on the source",
            )
            continue
        try:
            check_availability(entry, cfg_system)
        except ConfigurationError as exc:
            result.add_error(
                field=f"system.surface_preparation.sources[{index}].vertical_epsg",
                message=str(exc),
                current_value=entry.vertical_epsg,
                fix_hint="Prefetch the PROJ grids into the system directory or set vertical_offset_m on the source",
            )
    if not _surface_source_files_exist(cfg_system):
        return
    _validate_surface_resampling(cfg_system, result)
    if len(result.errors) == refused:
        _print_surface_missing_audit(cfg_system, result)


def _validate_fetch_buffer(cfg_system: Any, result: ValidationResult) -> None:
    """DR-11: ``fetch_buffer_m`` is required when a descriptor is named and the grid anchors are unset, else refused."""
    stanza = getattr(cfg_system, "surface_preparation", None)
    if stanza is None:
        return
    names_descriptor = any(entry.descriptor is not None for entry in stanza.sources) or (
        stanza.footprints is not None and stanza.footprints.descriptor is not None
    )
    anchors = (cfg_system.processed_xllcorner, cfg_system.processed_yllcorner, cfg_system.nrows, cfg_system.ncols)
    needed = names_descriptor and any(value is None for value in anchors)
    if needed and stanza.fetch_buffer_m is None:
        result.add_error(
            field="system.surface_preparation.fetch_buffer_m",
            message="A source or the footprints names a descriptor and the grid anchors are unset, so the fetch area "
            "is the watershed bounds grown by fetch_buffer_m, which is required",
            fix_hint="Set fetch_buffer_m in meters, or set processed_xllcorner, processed_yllcorner, ncols and nrows",
        )
    elif not needed and stanza.fetch_buffer_m is not None:
        result.add_error(
            field="system.surface_preparation.fetch_buffer_m",
            message="fetch_buffer_m is read only when a descriptor is named and the grid anchors are unset",
            current_value=stanza.fetch_buffer_m,
            fix_hint="Remove fetch_buffer_m",
        )


def _validate_data_years(cfg_system: Any, result: ValidationResult) -> None:
    """DR-10: the data-year check over the year-tracked rows of the in-memory preparation.

    Runs the one function preparation runs, over the same rows, and accumulates its refusals beside the
    others. A retrieval manifest not yet fetched, or an input file that does not exist, leaves the rows
    unbuildable; the source-file and retrieval checks report those, so this check waits for them.
    """
    stanza = getattr(cfg_system, "surface_preparation", None)
    if stanza is None:
        return
    from hhemt.surface.runner import year_inputs
    from hhemt.surface.years import check_data_years

    retrieved = Path(cfg_system.system_directory) / "surface" / "retrieved"
    descriptors = [entry.descriptor for entry in stanza.sources if entry.descriptor is not None]
    if stanza.footprints is not None and stanza.footprints.descriptor is not None:
        descriptors.append(stanza.footprints.descriptor)
    if not all((retrieved / key / "manifest.json").is_file() for key in descriptors):
        return
    try:
        check_data_years(year_inputs(stanza, cfg_system), stanza)
    except OSError:
        return
    except ConfigurationError as exc:
        result.add_error(field=f"system.{exc.field}", message=str(exc), fix_hint=exc.fix_hint)


def _validate_surface_resampling(cfg_system: Any, result: ValidationResult) -> None:
    """DR-4: the finest source states no ``resampling`` and every other source states one.

    The finest source is the one whose cell, in the system CRS at its native size, is smallest; a tie goes to the
    earlier source, as ``surface.merge.validate_sources`` decides it at run time.
    """
    import rasterio
    from rasterio import CRS
    from rasterio.warp import calculate_default_transform

    sources = cfg_system.surface_preparation.sources
    target = CRS.from_epsg(cfg_system.crs.horizontal_epsg)
    areas = []
    for index, entry in enumerate(sources):
        try:
            with rasterio.open(entry.path) as raster:
                declared = CRS.from_epsg(entry.horizontal_epsg)
                transform = (
                    raster.transform
                    if declared == target
                    else calculate_default_transform(declared, target, raster.width, raster.height, *raster.bounds)[0]
                )
        except rasterio.errors.RasterioIOError as exc:
            result.add_error(
                field=f"system.surface_preparation.sources[{index}].path",
                message=f"Cannot read {entry.path}: {exc}",
                current_value=str(entry.path),
                fix_hint="Point the source at a readable raster",
            )
            return
        areas.append(abs(transform.determinant))
    finest = min(range(len(sources)), key=areas.__getitem__)
    for index, entry in enumerate(sources):
        if index == finest and entry.resampling is not None:
            result.add_error(
                field=f"system.surface_preparation.sources[{index}].resampling",
                message=f"Source {entry.name!r} is the finest, so its resampling {entry.resampling!r} is never read",
                current_value=entry.resampling,
                fix_hint="Remove resampling from the finest source",
            )
        elif index != finest and entry.resampling is None:
            result.add_error(
                field=f"system.surface_preparation.sources[{index}].resampling",
                message=f"Source {entry.name!r} is not the finest source and states no resampling",
                fix_hint="Set resampling to nearest, bilinear, cubic or average",
            )


def _print_surface_missing_audit(cfg_system: Any, result: ValidationResult) -> None:
    """DR-5: print the per-cause audit, from the record once setup has published it, else from an in-memory merge."""
    import dataclasses
    import tempfile

    from hhemt.surface.ingest import load_source
    from hhemt.surface.locator import SurfaceProducts
    from hhemt.surface.merge import merge_sources
    from hhemt.surface.missing import audit_missing, print_audit
    from hhemt.surface.record import SurfaceRecord

    products = SurfaceProducts.for_system(cfg_system)
    if products.record.exists():
        stored = SurfaceRecord.read(products.record).missing_value_audit
        if stored:
            print_audit(stored)
            return
    try:
        with tempfile.TemporaryDirectory(prefix=".surface-preflight-") as temporary:
            staged = dataclasses.replace(
                products,
                merged_native=Path(temporary) / "merged_native.tif",
                supplying_source=Path(temporary) / "supplying_source.tif",
            )
            loaded = [load_source(entry, cfg_system) for entry in cfg_system.surface_preparation.sources]
            print_audit(audit_missing(merge_sources(loaded, staged)))
    except ConfigurationError as exc:
        result.add_error(
            field="system.surface_preparation.sources",
            message=str(exc),
            fix_hint="Correct the source declaration the message names",
        )


def _validate_footprint_treatment(cfg_system: Any, cfg_analysis: analysis_config, result: ValidationResult) -> None:
    """DR-10: the presence rule, and every listed adapter that cannot apply the configured treatment kind.

    ``footprint_treatment`` is required exactly when the system names a footprints source. An adapter that
    accepts surface products must declare the configured kind, or hold a prebuilt model entry covering them
    (DR-15), because it then builds no DEM of its own; an adapter that accepts none (standalone SWMM)
    reads no DEM and is outside the refusal. The refusal is accumulated beside the other preflight errors.
    """
    stanza = getattr(cfg_system, "surface_preparation", None)
    if stanza is None:
        return
    from hhemt.adapters.base import ScenarioInput
    from hhemt.surface.footprints import require_treatment

    treatment = getattr(cfg_analysis, "footprint_treatment", None)
    try:
        require_treatment(stanza, treatment)
    except ConfigurationError as exc:
        result.add_error(field="analysis.footprint_treatment", message=str(exc), fix_hint=exc.fix_hint)
        return
    if treatment is None:
        return
    for key, descriptor in _licensed_adapter_descriptors(cfg_analysis):
        if not descriptor.accepts_input(ScenarioInput.SURFACE_PRODUCTS):
            continue
        if treatment.kind in descriptor.footprint_treatments:
            continue
        if _prebuilt_entry_covers(cfg_analysis, key, descriptor, ScenarioInput.SURFACE_PRODUCTS):
            continue
        declared = sorted(descriptor.footprint_treatments) or "none"
        result.add_error(
            field="analysis.footprint_treatment.kind",
            message=(
                f"Adapter {key!r} reads the surface products and does not apply the footprint treatment "
                f"{treatment.kind!r}; it declares {declared}"
            ),
            current_value=treatment.kind,
            fix_hint=f"Choose a kind {key!r} declares, or drop {key!r} from adapter_keys",
        )


def _validate_initial_condition(cfg_analysis: analysis_config, result: ValidationResult) -> None:
    """DR-10: a set initial-water setting is refused for every listed adapter that cannot start from it.

    A set ``initial_condition`` stanza is judged by its ``source`` against each adapter's ``initial_water_sources``,
    and a set discharge raster against ``reads_initial_discharge``. One error names each refused key, so one run
    reports all of them; an unset setting refuses nothing.
    """
    stanza = getattr(cfg_analysis, "initial_condition", None)
    discharge_fields = [
        name
        for name in ("TRITON_initial_qx_raster", "TRITON_initial_qy_raster")
        if getattr(cfg_analysis, name, None) is not None
    ]
    for key, descriptor in _licensed_adapter_descriptors(cfg_analysis):
        if stanza is not None and stanza.source not in descriptor.initial_water_sources:
            reads = sorted(descriptor.initial_water_sources) or "no initial water source"
            result.add_error(
                field="analysis.initial_condition",
                message=(
                    f"Adapter {key!r} cannot start from the initial_condition source {stanza.source!r}; "
                    f"it reads {reads}"
                ),
                current_value=stanza.source,
                fix_hint=f"Drop {key!r} from adapter_keys, or unset initial_condition",
            )
        if discharge_fields and not descriptor.reads_initial_discharge:
            result.add_error(
                field=f"analysis.{discharge_fields[0]}",
                message=f"Adapter {key!r} reads no initial discharge, and the analysis sets {discharge_fields}",
                current_value=discharge_fields,
                fix_hint=f"Drop {key!r} from adapter_keys, or unset {' and '.join(discharge_fields)}",
            )


def _validate_equation_sets(key: str, descriptor, cfg_analysis: analysis_config, result: ValidationResult) -> None:
    """DR-7: a HEC-RAS adapter's equation sets are set and have a measured HEC-RAS text.

    The pipe set is read by a coupled key alone, the one with a pipe network.
    """
    from hhemt.adapters._hecras_project import EQUATION_SET_TEXTS

    for name in ("hecras_equation_set", "hecras_pipe_equation_set")[: 2 if descriptor.is_coupled else 1]:
        value = getattr(cfg_analysis, name, None)
        if value in EQUATION_SET_TEXTS[name]:
            continue
        measured = sorted(EQUATION_SET_TEXTS[name])
        tidal = (
            ". HEC's manual says of tidally influenced conditions: 'you have to use the full momentum based "
            "equation set'"
        )
        result.add_error(
            field=f"analysis.{name}",
            message=(
                f"Adapter {key!r} reads {name}, and it is unset"
                if value is None
                else f"Adapter {key!r}: {name} {value!r} has no measured HEC-RAS text"
            ),
            current_value=value,
            fix_hint=f"Set {name} to one of {measured}" + (tidal if name == "hecras_equation_set" else ""),
        )


def _validate_adapter_capabilities(
    cfg_system: system_config, cfg_analysis: analysis_config, result: ValidationResult
) -> None:
    """DR-3, DR-8 and DR-14: the refusals that read a descriptor's declared capability, before any run is queued.

    Boundary kinds: a record of the boundary layer whose kind a listed adapter does not translate is refused,
    naming the adapter, the record and the kind. Open edge: a listed adapter that cannot give an open edge is refused
    when its effective ``open_boundaries`` value is 1. Mesh: an adapter that declares mesh modes needs
    ``system.hecras_mesh`` set to one of them. Every refusal is accumulated.
    """
    from hhemt import water_level_boundary as wlb

    unregistered = sorted(
        key
        for key in (getattr(cfg_analysis, "open_boundaries_by_adapter", None) or {})
        if not registry.is_registered(key)
    )
    if unregistered:
        result.add_error(
            field="analysis.open_boundaries_by_adapter",
            message=f"open_boundaries_by_adapter names key(s) {unregistered} that no registered adapter has",
            current_value=unregistered,
            fix_hint="Name a registered adapter key, or remove the entry",
        )
    descriptors = list(_licensed_adapter_descriptors(cfg_analysis))
    records: tuple = ()
    if any(d.external_boundary_kinds != EXTERNAL_BOUNDARY_KINDS for _key, d in descriptors):
        records, _problems = wlb.boundary_records_for(cfg_analysis, cfg_system)
    mesh = getattr(cfg_system, "hecras_mesh", None)
    for key, descriptor in descriptors:
        untranslated = [
            (record.index, record.kind)
            for record in records
            if record.kind in wlb.BOUNDARY_TYPES and record.kind not in descriptor.external_boundary_kinds
        ]
        if untranslated:
            result.add_error(
                field="analysis.external_boundary_type_attribute",
                message=(
                    f"Adapter {key!r} translates the boundary kinds {sorted(descriptor.external_boundary_kinds)}; "
                    f"the boundary layer holds record(s) of another kind: {untranslated}"
                ),
                current_value=untranslated,
                fix_hint=f"Change those records to a kind {key!r} translates, or drop {key!r} from adapter_keys",
            )
        effective = effective_open_boundaries(cfg_analysis, key)
        if effective == 1 and not descriptor.gives_open_edge:
            overridden = key in (getattr(cfg_analysis, "open_boundaries_by_adapter", None) or {})
            result.add_error(
                field="analysis.open_boundaries_by_adapter" if overridden else "analysis.open_boundaries",
                message=f"Adapter {key!r} cannot give an open edge, and its open_boundaries value is 1",
                current_value=effective,
                fix_hint=f"Set open_boundaries_by_adapter: {{{key}: 0}}",
            )
        if not descriptor.mesh_modes:
            continue
        _validate_equation_sets(key, descriptor, cfg_analysis, result)
        if mesh is None:
            result.add_error(
                field="system.hecras_mesh",
                message=f"Adapter {key!r} reads a mesh setting, and system.hecras_mesh is unset",
                fix_hint=f"Set hecras_mesh.mode to one of {sorted(descriptor.mesh_modes)}",
            )
        elif mesh.mode not in descriptor.mesh_modes:
            result.add_error(
                field="system.hecras_mesh.mode",
                message=(
                    f"Adapter {key!r} does not read the mesh mode {mesh.mode!r}; it reads "
                    f"{sorted(descriptor.mesh_modes)}"
                ),
                current_value=mesh.mode,
                fix_hint=f"Set hecras_mesh.mode to one of {sorted(descriptor.mesh_modes)}",
            )
        if not getattr(cfg_system, "toggle_use_constant_mannings", True) and getattr(
            cfg_system, "hecras_mannings", "refuse"
        ) not in ("raster_mean", "land_cover_raster"):
            result.add_error(
                field="system.hecras_mannings",
                message=(
                    f"Adapter {key!r} writes one Manning's n, and the system uses a Manning's raster "
                    "(toggle_use_constant_mannings is false) with hecras_mannings 'refuse'"
                ),
                current_value=getattr(cfg_system, "hecras_mannings", "refuse"),
                fix_hint=(
                    "Set toggle_use_constant_mannings and constant_mannings, or set hecras_mannings: raster_mean "
                    "(one n) or land_cover_raster (the roughness raster, classed)"
                ),
            )


def _validate_open_water_seeding(
    cfg_system: system_config, cfg_analysis: analysis_config, result: ValidationResult
) -> None:
    """DR-7: every seeded polygon names an outfall that one water_level record lists, and no polygon overlaps another.

    One error carries every offender, so one run reports all of them; an analysis that does not seed refuses nothing.
    """
    from hhemt.surface.seeding import seeding_problems

    problems = seeding_problems(cfg_system, cfg_analysis)
    if problems:
        assert cfg_analysis.initial_condition is not None  # only a seeding condition yields problems
        result.add_error(
            field="analysis.initial_condition",
            message="Open-water seeding cannot run:\n  " + "\n  ".join(problems),
            current_value=cfg_analysis.initial_condition.source,
            fix_hint="Name, for each polygon, an outfall that one water_level boundary record lists, and keep the "
            "polygons apart",
        )


def _validate_storage_dispositions(
    cfg_system: system_config, cfg_analysis: analysis_config, result: ValidationResult
) -> None:
    """Check storage only for listed adapters whose network model holds it; they read the storage-filled surface."""
    from hhemt.adapters.base import ScenarioInput

    if not any(
        descriptor.network_holds_storage
        and not _prebuilt_entry_covers(cfg_analysis, key, descriptor, ScenarioInput.SURFACE_PRODUCTS)
        for key, descriptor in _licensed_adapter_descriptors(cfg_analysis)
    ):
        return
    model = getattr(cfg_system, "SWMM_model", None)
    if model is None:
        return

    from hhemt.exceptions import ProcessingError
    from hhemt.surface.storage import storage_disposition_issues

    stanza = getattr(cfg_system, "surface_preparation", None)
    try:
        result.errors.extend(
            storage_disposition_issues(
                Path(model), getattr(stanza, "storage", None), horizontal_epsg=cfg_system.crs.horizontal_epsg
            )
        )
    except (OSError, ProcessingError):
        # System validation already reports an unavailable or unparseable SWMM model.
        return
    except ConfigurationError as exc:
        result.add_error(field=f"system.{exc.field}", message=str(exc), fix_hint=exc.fix_hint)


def _prebuilt_entry_covers(cfg_analysis: Any, key: str, descriptor: Any, product: Any) -> bool:
    """Whether the analysis names a prebuilt entry for ``key`` and its descriptor declares ``product`` prebuilt."""
    entries = getattr(cfg_analysis, "prebuilt_model_directories", None) or {}
    return key in entries and str(getattr(product, "value", product)) in descriptor.prebuilt_contents


def _validate_prebuilt_model_directories(cfg_analysis: analysis_config, result: ValidationResult) -> None:
    """DR-15: an entry needs an adapter that declares prebuilt contents, dataset licenses, and an existing path.

    Every entry is judged and every refusal accumulated, so one run reports all of them.
    """
    entries = getattr(cfg_analysis, "prebuilt_model_directories", None) or {}
    for key, entry in entries.items():
        field = f"analysis.prebuilt_model_directories[{key}]"
        if not registry.is_registered(key):
            result.add_error(
                field=field,
                message=f"Adapter {key!r} is not registered, so it declares no prebuilt contents",
                fix_hint="Name a registered adapter key, or remove the entry",
            )
        else:
            try:
                declared = registry.descriptor(key).prebuilt_contents
            except registry.AdapterLicenseError:
                declared = None  # The license refusal reports this key.
            if declared is not None and not declared:
                result.add_error(
                    field=field,
                    message=f"Adapter {key!r} declares no prebuilt contents, so it takes no prebuilt model directory",
                    fix_hint="Remove the entry, or use an adapter whose descriptor declares prebuilt_contents",
                )
        if not entry.dataset_licenses:
            result.add_error(
                field=f"{field}.dataset_licenses",
                message=f"The prebuilt model directory of {key!r} declares no dataset licenses",
                fix_hint="List each dataset as {dataset, license}, with an SPDX identifier or 'unknown'",
            )
        if not Path(entry.path).exists():
            result.add_error(
                field=f"{field}.path",
                message=f"The prebuilt model directory of {key!r} does not exist: {entry.path}",
                current_value=str(entry.path),
                fix_hint="Point path at an existing directory",
            )


def provisional_footprint_fraction(cfg_system: Any, *, reuse: bool):
    """The footprint area-fraction raster the system setup will publish, for a refusal that runs before setup.

    With ``reuse`` and a published ``footprint_fraction.tif`` it is read from the system directory. Otherwise
    the stanza's ingest, merge, aggregation and footprint stages run into a temporary directory that is
    discarded, through the same implementations setup uses, and nothing is written under the system.
    """
    import dataclasses
    import tempfile

    from hhemt.surface import aggregate, footprints, outside_watershed
    from hhemt.surface.ingest import load_source
    from hhemt.surface.locator import SurfaceProducts
    from hhemt.surface.merge import merge_sources
    from hhemt.surface.missing import treat_missing

    products = SurfaceProducts.for_system(cfg_system)
    if reuse and products.footprint_fraction.exists():
        return aggregate.read_product(products.footprint_fraction)
    stanza = cfg_system.surface_preparation
    with tempfile.TemporaryDirectory(prefix=".footprint-preflight-") as temporary:
        staged = dataclasses.replace(
            products,
            **{
                field.name: Path(temporary) / getattr(products, field.name).name
                for field in dataclasses.fields(products)
                if field.name != "_system"
            },
        )
        merged = merge_sources([load_source(entry, cfg_system) for entry in stanza.sources], staged)
        treat_missing(merged, stanza.missing_values)
        terrain = outside_watershed.apply(aggregate.to_prepared_grid(merged, staged, stanza), cfg_system, stanza)
        aggregate.write_product(terrain, staged.dem)
        footprints.build(stanza, cfg_system, staged)
        return aggregate.read_product(staged.footprint_fraction)


def _validate_adapter_licenses(
    cfg_system: system_config,
    cfg_analysis: analysis_config,
    result: ValidationResult,
    cfg_hpc_system: Any | None = None,
) -> None:
    """Accumulate DR-12's declaration, provision-route and terms-acceptance refusals, per adapter and stage.

    Each enabled adapter's routes are those of its own stages (DR-3). A stage that runs in an image needs the
    cluster's container settings whatever ``execution_environment`` says (DR-5), and each configured image or engine
    is re-hashed against its SHA-256 (DR-4), a mismatch naming the adapter and the stage.
    """
    accepted = getattr(cfg_system, "solver_license_acceptance", {})
    container = getattr(cfg_hpc_system, "container", None)
    for key in enabled_keys(cfg_analysis):
        if not registry.is_registered(key):
            continue  # The model-selection check reports unknown keys.
        try:
            descriptor = registry.descriptor(key)
        except registry.AdapterLicenseError as exc:
            result.add_error(field=f"analysis.adapter_keys[{key}].license", message=str(exc))
            continue
        stages = configured_stages(key, cfg_system)
        routes = {provision_routes(key, stage, cfg_system, cfg_hpc_system) for stage in stages}
        for refusal in license_refusals(descriptor, routes=routes, accepted=accepted):
            result.add_error(field=f"analysis.adapter_keys[{key}].license", message=refusal)
        entries = (getattr(cfg_system, "solver_images", None) or {}).get(key) or {}
        for stage in stages:
            field = f"analysis.adapter_keys[{key}].solver_images[{stage.name}]"
            if stage.image is not None and container is None:
                result.add_error(
                    field=field,
                    message=(
                        f"adapter {key!r}, stage {stage.name!r} runs in a container image, so "
                        "hpc_system_config.container must be set"
                    ),
                )
                continue
            if stage.name in entries:
                try:
                    verify_solver_image(
                        key, stage.name, entries[stage.name], None if container is None else container.sif_root
                    )
                except ConfigurationError as exc:
                    result.add_error(field=field, message=str(exc))


def preflight_validate(
    cfg_system: system_config,
    cfg_analysis: analysis_config,
    report_cfg: Any | None = None,
    cfg_hpc_system: Any | None = None,
    build_sifs: bool = False,
) -> ValidationResult:
    """Run full preflight validation on system and analysis configs.

    This is the main entry point for validation before launching simulations.
    Collects all validation issues and returns consolidated result.

    Args:
        cfg_system: System configuration
        cfg_analysis: Analysis configuration
        report_cfg: Optional report configuration. When provided, the
            interactive-output runtime-dependency check runs (warns when
            ``interactive.enabled=True`` but ``plotly`` / ``datashader``
            fail to import). Typed as ``Any`` to avoid a circular import
            from ``config.report``.
        cfg_hpc_system: Optional per-HPC-system config. When provided, the
            Phase-2 per-partition runtime preflight runs (errors when a per-rule
            runtime exceeds its partition's ``max_runtime`` cap). Typed as
            ``Any`` to avoid a circular import from ``config.hpc_system``.

    Returns:
        ValidationResult with all errors and warnings

    Example:
        >>> result = preflight_validate(sys_cfg, analysis_cfg)
        >>> if not result.is_valid:
        >>>     print(result)
        >>>     result.raise_if_invalid()  # Raises ConfigurationError
    """
    result = ValidationResult(context="preflight")
    _validate_adapter_licenses(cfg_system, cfg_analysis, result, cfg_hpc_system)

    # Validate system config
    sys_result = validate_system_config(cfg_system)
    result.merge(sys_result)

    # Validate analysis config
    analysis_result = validate_analysis_config(cfg_analysis, cfg_hpc_system=cfg_hpc_system)
    result.merge(analysis_result)

    # Validate data cross-consistency
    data_result = validate_data_consistency(cfg_system, cfg_analysis)
    result.merge(data_result)

    # Per-member system config validation (Phase 4): runs only when the
    # sensitivity CSV declares a `system_config_yaml` column. Surfaces existence,
    # validity, model-toggle-consistency, and canonical-YAML-correctness errors
    # before TRITONSWMM_sensitivity_analysis.__init__ would otherwise raise them
    # at instantiation time. Needs cfg_system (for master toggles) — invoked
    # here at the preflight_validate level rather than from inside
    # _validate_toggle_dependencies_analysis (which lacks cfg_system).
    _validate_sensitivity_file_readable(cfg_analysis, result)
    # DR-12: the list is one property of the analysis, so a row that overlays it is refused here.
    _validate_sensitivity_rows_keep_the_list(cfg_analysis, result)
    _validate_per_member_system_configs(cfg_system, cfg_analysis, result, cfg_hpc_system)
    # Re-parented here from _validate_water_level_boundary_data: this is a whole-analysis
    # check and needs BOTH configs to resolve the rule-(1) forcing variable set.
    _validate_selected_event_forcing_extent(cfg_analysis, cfg_system, result)
    # Same placement rationale: a whole-analysis config check that must be reachable
    # from preflight, sharing its predicate with the consumer so the two cannot drift.
    _validate_event_window_columns(cfg_analysis, result)
    # DR-12: every planned run must be one the scenario set can prepare for the adapter that
    # runs it. A listed adapter reading an input the scenarios do not carry can never finish.
    _validate_run_capability(cfg_system, cfg_analysis, result)
    # DR-8: every enabled adapter must declare every SWMM section of every role it reads. An
    # under-declaring adapter would otherwise pass preflight and lose a section at derive time.
    _validate_declared_role_sections(cfg_analysis, result)
    # DR-9: the runoff source the analysis selects must be one every enabled adapter declares, and rain_on_grid
    # needs the gauge mapping and the outside-zone rate.
    _validate_runoff_source(cfg_system, cfg_analysis, result)
    # DR-11: every value an enabled adapter reads that the SWMM description lacks must be supplied, complete.
    _validate_supplementary_inputs(cfg_system, cfg_analysis, result)
    _validate_surface_held_storage(cfg_system, cfg_analysis, result)

    # Per-(member_id, resource-column) partition-cap scan (reproducibility C8, ADR-10).
    # No-op unless cfg_hpc_system is supplied AND the sensitivity CSV is readable, so
    # native / non-reprex preflight is byte-identical. Emits the reprex problem pairs
    # when validation.py is re-aimed at a target HPC profile via bundle._reprex.reprex.
    _validate_per_member_row_caps(cfg_analysis, cfg_hpc_system, result)
    # The analysis's own request against the PartitionSpec caps that bound a task's shape
    # (max_cpus_per_task, max_mem_mb_per_cpu, supports_mpi, available_gpu_models).
    _validate_partition_spec_caps_for_analysis(cfg_analysis, cfg_hpc_system, result)

    # Per-row partition variation requires batch_job mode (DQ6). Runs only when
    # the sensitivity CSV varies the ensemble partition across rows.
    _validate_per_row_partition_requires_batch_job(cfg_analysis, result)

    # Setup-rule memory sizing sanity check (warning only — does not fail-fast).
    _validate_setup_mem_sizing(cfg_system, cfg_analysis, result)

    # Interactive-output runtime-dependency check (Phase 1 substrate).
    # Warns only — does not fail-fast — because the matplotlib branch
    # remains the default until Phase 9 flips ``interactive.enabled`` to True.
    if report_cfg is not None:
        _check_interactive_dependencies(report_cfg, result)
        _check_static_backend_kaleido_available(report_cfg, result)

    # ADR-1 (R10) / ADR-21: container-mode requires a resolvable ContainerSpec and an image at the identity path.
    # No-op in native mode (byte-identical to today's preflight).
    _validate_container_config(cfg_analysis, cfg_hpc_system, result, cfg_system, build_sifs=build_sifs)

    # R6: a multi-resume interruption schedule is unsafe under
    # multi_sim_run_method='1_job_many_srun_tasks' (no job-end cgroup reap).
    _validate_resume_interruption_schedule(cfg_analysis, result)

    # The exchange flux decodes a file only the coupled model writes.
    _validate_coupling_exchange_flow(cfg_system, cfg_analysis, result)
    _validate_clear_scenario_timeseries(cfg_analysis, result)
    _validate_timeseries_keep(cfg_system, cfg_analysis, result)
    _validate_observation_interval(cfg_system, cfg_analysis, result)
    _validate_timeseries_discard_observation_points(cfg_system, cfg_analysis, result)
    _validate_swmm_threads(cfg_system, cfg_analysis, result)
    _validate_surface_preparation_reads(cfg_system, cfg_analysis, result)
    _validate_fetch_buffer(cfg_system, result)
    _validate_data_years(cfg_system, result)
    _validate_footprint_treatment(cfg_system, cfg_analysis, result)
    _validate_initial_condition(cfg_analysis, result)
    _validate_adapter_capabilities(cfg_system, cfg_analysis, result)
    _validate_open_water_seeding(cfg_system, cfg_analysis, result)
    _validate_prebuilt_model_directories(cfg_analysis, result)
    _validate_external_boundaries(cfg_system, cfg_analysis, result)
    if result.is_valid and cfg_analysis.toggle_sensitivity_analysis:
        _print_sensitivity_plan(cfg_system, cfg_analysis)
    return result


def _print_sensitivity_plan(cfg_system, cfg_analysis):
    """Print the same class matrix the sensitivity driver persists, without constructing systems or compiling."""
    from types import SimpleNamespace

    import pandas as pd

    from hhemt.sensitivity_analysis import (
        _is_analysis_overlay_column,
        _is_hpc_overlay_column,
        _is_system_overlay_column,
        _member_analysis_overlay_cells,
        _strip_system_prefix,
    )
    from hhemt.sensitivity_classes import build_class_table

    df = _read_sensitivity_file(cfg_analysis.sensitivity_analysis, getattr(cfg_analysis, "analysis_dir", None))
    df = df.set_index("member_id")
    overlay_columns = [c for c in df.columns if _is_hpc_overlay_column(c) or _is_analysis_overlay_column(c)]
    yaml_systems = _load_yaml_row_system_configs(df, cfg_system)
    members = {}
    event_counts = {}
    for mid, row in df.iterrows():
        system_base = yaml_systems.get(str(mid), cfg_system)
        system_overlay = {
            _strip_system_prefix(name): value
            for name, value in row.items()
            if _is_system_overlay_column(name) and not pd.isna(value)
        }
        system = type(system_base).model_validate({**system_base.model_dump(), **system_overlay})
        analysis = type(cfg_analysis).model_validate(
            {
                **cfg_analysis.model_dump(),
                **_member_analysis_overlay_cells(row[overlay_columns]),
            }
        )
        members[str(mid)] = SimpleNamespace(cfg_analysis=analysis, _system=SimpleNamespace(cfg_system=system))
        event_counts[str(mid)] = len(pd.read_csv(analysis.weather_events_to_simulate))
    build_class_table(members, cfg_analysis).print_plan(event_counts)


_NODE_LOCAL_ACK_ENV = "HHEMT_ALLOW_NODE_LOCAL_CONFIGS"


#: Config fields typed ``str`` whose value, other than the literal ``ALL``, is a file path. They are not ``Path``
#: fields because a bundle's path policy (``bundle/_path_policy.py``) would then have to carry them.
_PATH_VALUED_STR_FIELDS = ("swmm_diagnostic_links",)


def _iter_config_paths(cfg) -> list[tuple[str, Path]]:
    """Return every ``(field_name, Path)`` pair the LIVE config model holds.

    Derived from ``type(cfg).model_fields`` rather than from a hand-maintained
    table so a new ``Path`` field is covered the moment it is declared.
    ``bundle/_path_policy.py::_PATH_FIELD_POLICY`` enumerates the same 21 fields
    for a DIFFERENT purpose (bundle-emit rewriting) and is deliberately not
    reused: it is keyed to emit policy, its ``IS_NONE_ACCEPTABLE`` members are
    excluded on report-regen grounds rather than visibility grounds, and it
    structurally cannot carry the config-YAML paths themselves.
    """
    out: list[tuple[str, Path]] = []
    for name in type(cfg).model_fields:
        value = getattr(cfg, name, None)
        if isinstance(value, Path):
            out.append((name, value))
        elif name in _PATH_VALUED_STR_FIELDS and isinstance(value, str) and value != "ALL":
            # A str field that names a file (the solver reads it by path) is invisible to the Path test above, so a
            # file kept on a node-local filesystem would pass the guard and be unreadable on the compute node.
            out.append((name, Path(value)))
        elif isinstance(value, list | tuple):
            out.extend((f"{name}[{i}]", v) for i, v in enumerate(value) if isinstance(v, Path))
    return out


def assert_configs_visible_cross_node(
    cfg_system: system_config,
    cfg_analysis: analysis_config,
    config_yamls: dict[str, Path | None],
    *,
    mode: str,
) -> None:
    """Refuse a SLURM-locus submission whose inputs sit on a node-local filesystem.

    Under ``slurm`` every Snakemake rule is dispatched to a COMPUTE node and reads
    its ``--system-config`` / ``--analysis-config`` arguments (and everything those
    configs name) by ABSOLUTE path. A path under the system temp dir is node-local,
    so the allocation is consumed and the rule dies on a bare ``FileNotFoundError``
    hours later. Refuse on the login node instead.

    Mirrors the same-class refusal at ``experiments.py`` (container-mode ingest whose
    bundle_root sits under the temp dir) and the same refuse-plus-acknowledge idiom as
    ``swmm_runoff_modeling.py``'s unvalidated-stack guard.

    Called from FOUR facades: ``Analysis.submit_workflow`` / ``reprocess`` and their
    ``TRITONSWMM_sensitivity_analysis`` twins. Each dispatches to compute nodes and
    each is separately reachable, so each calls this directly; the predicate is pure,
    so the doubled call on a dispatch path costs nothing.

    ``mode`` is the RESOLVED locus whenever the caller resolved one -- notably an
    explicit ``execution_mode="slurm"`` on a ``multi_sim_run_method="local"`` analysis,
    which arrives here as ``"slurm"`` and refuses correctly. The ``auto`` arm below
    therefore needs only the config-family term, unlike ``workflow.py``'s report-tail
    predicate, which needs a second ``_resolved_execution_locus`` term precisely because
    by that point the override has been folded in and is no longer readable off the config.

    The rule itself is NOT restated here. It lives in
    ``orchestration.resolve_execution_locus``, which this function calls and which
    every other locus-needing site calls too. It formerly stood in seven places,
    three of them verbatim copies, and two of those seven disagreed at
    ``(auto, None)`` -- unreachable only because the config field is a ``Literal``
    with a default. Do not re-derive the mapping here.
    """
    import os
    import tempfile

    from hhemt.orchestration import resolve_execution_locus

    if os.environ.get(_NODE_LOCAL_ACK_ENV) == "1":
        return
    if resolve_execution_locus(mode, cfg_analysis.multi_sim_run_method) != "slurm":
        return

    sys_tmp = Path(tempfile.gettempdir()).resolve()
    offenders: list[str] = []
    for label, yaml_path in config_yamls.items():
        if yaml_path is not None and Path(yaml_path).resolve().is_relative_to(sys_tmp):
            offenders.append(f"{label} {yaml_path}")
    for cfg in (cfg_system, cfg_analysis):
        for name, value in _iter_config_paths(cfg):
            if value.resolve().is_relative_to(sys_tmp):
                offenders.append(f"{type(cfg).__name__}.{name} = {value}")
    if not offenders:
        return

    raise ConfigurationError(
        field="analysis_dir",
        message=(
            f"Refusing to submit a SLURM workflow whose inputs sit under the system temp "
            f"dir ({sys_tmp}), which is NODE-LOCAL on an HPC cluster. Every Snakemake rule "
            f"is dispatched to a COMPUTE node that cannot see an orchestrator-local path, "
            f"so the allocation is consumed and the rule dies on a bare FileNotFoundError. "
            f"Offending input(s):\n  "
            + "\n  ".join(offenders)
            + f"\nRemedies, most durable first: (1) stage on a SHARED filesystem "
            f"(e.g. /scratch/$USER/...), or point $TMPDIR at shared scratch; (2) if the "
            f"tree already exists and cannot be re-staged -- the reprocess case -- re-run "
            f"with execution_mode='local' so no rule leaves this node; (3) if your $TMPDIR "
            f"IS already a shared filesystem, set {_NODE_LOCAL_ACK_ENV}=1 to bypass at "
            f"your own risk."
        ),
        config_path=config_yamls.get("--analysis-config"),
    )
