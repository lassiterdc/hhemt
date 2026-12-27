"""Orchestrate dry-run / apply / verify of a migration sequence.

Public entry points:
    run_migration(target_dir, *, target=None, apply=False, cfg_paths=None)
    status(target_dir)
    baseline(target_dir, version, *, force=False)
    verify(target_dir)

`MigrationContext` (Phase 2) is the per-migration scratch surface;
runner.py constructs one per migration.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from hhemt.version_migration import registry, state
from hhemt.version_migration.constants import (
    LAYOUT_VERSION,
    MINIMUM_SUPPORTED_VERSION,
)
from hhemt.version_migration.exceptions import (
    BaselineRequiredError,
    LayoutVersionError,
    MigrationConflictError,
)

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    target_dir: Path
    current_version: int
    target_version: int
    migrations_planned: list[str]
    migrations_applied: list[str]
    applied: bool


def status(target_dir: Path) -> RunResult:
    """Report current versus LAYOUT_VERSION without mutating anything."""
    current = _resolve_current(target_dir)
    plan_modules = registry.plan(current, LAYOUT_VERSION) if current >= 0 else []
    return RunResult(
        target_dir=target_dir,
        current_version=current,
        target_version=LAYOUT_VERSION,
        migrations_planned=[m.module_name for m in plan_modules],
        migrations_applied=[],
        applied=False,
    )


def baseline(target_dir: Path, version: int, *, force: bool = False) -> RunResult:
    """Stamp _version.json at ``version`` without running migrations."""
    if version < MINIMUM_SUPPORTED_VERSION or version > LAYOUT_VERSION:
        raise LayoutVersionError(
            current=-1,
            target=version,
            reason=(f"baseline {version} outside supported range [{MINIMUM_SUPPORTED_VERSION}, {LAYOUT_VERSION}]"),
        )
    existing = state.read_version_file(target_dir)
    if existing is not None and existing.layout_version != version and not force:
        raise LayoutVersionError(
            current=existing.layout_version,
            target=version,
            reason="refusing to baseline over existing _version.json without --force",
        )
    if existing is None:
        state.stamp_new_target(target_dir, version, mode="established")
    else:
        if version < existing.layout_version:
            # --force path: dropping below current resets history (semantic
            # mismatch between layout_version and history would otherwise
            # be a logical inconsistency).
            new_state = state.VersionState(
                layout_version=version,
                toolkit_version=existing.toolkit_version,
                created_at=existing.created_at,
                migration_history=[],
            )
        else:
            new_state = _replace_layout(existing, version)
        state.write_version_file(target_dir, new_state)
    return RunResult(
        target_dir=target_dir,
        current_version=version,
        target_version=version,
        migrations_planned=[],
        migrations_applied=[],
        applied=True,
    )


def _replace_layout(existing: state.VersionState, version: int) -> state.VersionState:
    return state.VersionState(
        layout_version=version,
        toolkit_version=existing.toolkit_version,
        created_at=existing.created_at,
        migration_history=existing.migration_history,
    )


def run_migration(
    target_dir: Path,
    *,
    target: int | None = None,
    apply: bool = False,
    cfg_paths: dict[str, Path] | None = None,
    skip_nested_analyses: bool = False,
) -> RunResult:
    """Plan the migration sequence for ``target_dir`` and apply the sequence when ``apply`` is true.

    Renamed from ``migrate`` to disambiguate from the package name and CLI
    verb.

    The optional ``cfg_paths`` maps ``{"system": Path, "analysis": Path}`` and is
    threaded into every MigrationContext via ``_construct_context``.
    Migrations whose ``upgrade()`` calls
    ``ctx.build_expected_slugs_for_current_version()`` require ``cfg_paths``. V0001 is the current case.
    Other migrations ignore ``cfg_paths``.

    ``skip_nested_analyses`` is for a system directory. Some migrations walk the whole tree under ``target_dir``.
    With ``skip_nested_analyses`` set, no operation of a migration touches an analysis directory held below
    ``target_dir``.
    """
    target = LAYOUT_VERSION if target is None else target
    current = _resolve_current(target_dir)
    if current < MINIMUM_SUPPORTED_VERSION:
        raise LayoutVersionError(
            current=current,
            target=target,
            reason=(
                f"current layout_version={current} below "
                f"MINIMUM_SUPPORTED_VERSION={MINIMUM_SUPPORTED_VERSION}; "
                f"this analysis is too old to migrate"
            ),
        )
    plan_modules = registry.plan(current, target)
    if not plan_modules:
        logger.info(
            "[%s] current=%d, target=%d, no migrations needed",
            target_dir,
            current,
            target,
        )
        return RunResult(
            target_dir=target_dir,
            current_version=current,
            target_version=target,
            migrations_planned=[],
            migrations_applied=[],
            applied=apply,
        )

    # If _version.json is absent but detection inferred a version from
    # layout artifacts, stamp it before the first record_migration bumps it.
    # Dry-run path does not mutate disk.
    if apply and state.read_version_file(target_dir) is None:
        state.stamp_new_target(target_dir, current, mode="established")

    applied: list[str] = []
    for m in plan_modules:
        ctx = _construct_context(target_dir, m, dry_run=not apply, cfg_paths=cfg_paths)
        try:
            m.upgrade(ctx)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # Narrow wrapping: OSError covers filesystem conflicts;
            # ValueError / KeyError cover primitive argument validation;
            # TypeError catches Pydantic model-class resolution failures.
            # Programming errors (AttributeError, NameError) propagate
            # as-is so they are not mistaken for retryable migration
            # conflicts.
            raise MigrationConflictError(
                version=m.version_to,
                op_index=len(ctx.plan),
                reason=str(exc),
            ) from exc
        if skip_nested_analyses:
            ctx.plan = [op for op in ctx.plan if not _touches_nested_analysis(op.args.values(), target_dir)]
        for op in ctx.plan:
            print(f"[V{m.version_to:04d}] {op}", flush=True)
        if apply:
            ctx.execute()
            state.record_migration(target_dir, m.version_from, m.version_to, m.module_name)
            applied.append(m.module_name)
    return RunResult(
        target_dir=target_dir,
        current_version=current,
        target_version=target,
        migrations_planned=[m.module_name for m in plan_modules],
        migrations_applied=applied,
        applied=apply,
    )


#: An analysis directory holds at least one of these; a system directory holds none at its root.
_ANALYSIS_MARKERS = (
    "_version.json",
    "log.json",
    "cfg_analysis.yaml",
    "Snakefile",
    "sims",
    "members",
    "subanalyses",
    "analysis_datatree.zarr",
    "experiment_datatree.zarr",
    "sensitivity_datatree.zarr",
)

_SNAKEFILE_SYSTEM_CONFIG = re.compile(r"""--system-config[ =]+([^\s'"\\]+)""")


def is_system_directory(target_dir: Path) -> bool:
    """True when ``target_dir`` holds the system log and no analysis log."""
    return (target_dir / "system_log.json").is_file() and not (target_dir / "log.json").is_file()


def _touches_nested_analysis(values, system_dir: Path) -> bool:
    for value in values:
        if not isinstance(value, str | Path) or not Path(value).is_relative_to(system_dir):
            continue
        path = Path(value)
        while path != system_dir:
            if any((path / marker).exists() for marker in _ANALYSIS_MARKERS):
                return True
            path = path.parent
    return False


def find_system_directories(analysis_dir: Path, system_config: Path | None = None) -> tuple[list[Path], list[str]]:
    """The system directories of the analysis at ``analysis_dir``, and why any other candidate was rejected.

    The answer comes from system configs. ``system_config`` is read when given. Without that argument, the configs
    that the analysis records are read, namely the ``--system-config`` of every Snakefile and the ``cfg_system.yaml``
    of the analysis. The generated per-target configs are read in both cases.

    An analysis with no such config is placed by the parent folder. The parent must hold both a layout record and a
    system log, and the stored analysis config must state no ``analysis_dir``. An empty list means the system
    directory is unknown.
    """
    configs: list[Path] = [system_config] if system_config is not None else []
    if system_config is None:
        for snakefile in sorted(analysis_dir.glob("Snakefile*")):
            if snakefile.is_file():
                text = snakefile.read_text(errors="replace")
                configs.extend(analysis_dir / match for match in _SNAKEFILE_SYSTEM_CONFIG.findall(text))
        if (analysis_dir / "cfg_system.yaml").is_file():
            configs.append(analysis_dir / "cfg_system.yaml")
    configs.extend(sorted((analysis_dir / "_generated").glob("target_*.yaml")))

    found: dict[Path, None] = {}
    unused: list[str] = []
    for config in dict.fromkeys(configs):
        try:
            stated = yaml.safe_load(config.read_text())["system_directory"]
            directory = Path(stated)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
            unused.append(f"{config} states no readable system_directory ({type(exc).__name__}: {exc})")
            continue
        if directory.is_absolute() and directory.is_dir():
            found[directory.resolve()] = None
        else:
            unused.append(f"{config} names system_directory {stated!r}, which is no directory here")
    if configs:
        return list(found), unused

    parent = analysis_dir.resolve().parent
    if not (is_system_directory(parent) and state.read_version_file(parent) is not None):
        return [], ["the analysis records no system config and its parent folder is not a system directory"]
    stored = analysis_dir / "cfg_analysis.yaml"
    if stored.is_file():
        try:
            explicit = yaml.safe_load(stored.read_text()).get("analysis_dir")
        except (OSError, ValueError, AttributeError, yaml.YAMLError) as exc:
            return [], [f"{stored} cannot be read ({type(exc).__name__}: {exc})"]
        if explicit is not None:
            return [], [f"the analysis records no system config and {stored} states its own analysis_dir"]
    return [parent], []


def _construct_context(
    target_dir: Path,
    m: registry.MigrationModule,
    *,
    dry_run: bool,
    cfg_paths: dict[str, Path] | None = None,
):
    """Construct a MigrationContext.

    Phase 1 defers to the Phase-2 `MigrationContext` when available. Phase 2
    implements the real DSL; Phase 1 has no migrations registered, so this
    path is only exercised when a synthetic migration is wired in for
    testing.
    """
    from hhemt.version_migration.context import (  # Phase 2
        MigrationContext,
    )

    return MigrationContext(
        target_dir=target_dir,
        dry_run=dry_run,
        migration_id=m.module_name,
        cfg_paths=cfg_paths,
    )


def _resolve_current(target_dir: Path) -> int:
    inferred = state.infer_layout_version(target_dir)
    if inferred is None:
        raise BaselineRequiredError(target_dir)
    return inferred


def verify(target_dir: Path) -> bool:
    """Compare target_dir to schema/layout_schema_v{LAYOUT_VERSION}.json.

    Returns True if _version.json shows the current LAYOUT_VERSION,
    False otherwise. No schema-walk comparison is made.
    """
    st = state.read_version_file(target_dir)
    if st is None:
        return False
    return st.layout_version == LAYOUT_VERSION
