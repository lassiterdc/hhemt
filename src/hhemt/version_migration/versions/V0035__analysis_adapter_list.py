"""V0035: the model selection moves from three system switches into one analysis list.

Layout 34 selected the models with three ``system_config`` booleans (``toggle_triton_model``,
``toggle_tritonswmm_model``, ``toggle_swmm_model``). From layout 35 the selection is ONE
``analysis_config`` list, ``adapter_keys``, holding registered adapter keys (ADR-3, ADR-4), and the
three booleans are no longer config fields at all: ``extra="forbid"`` makes a tree that keeps them
unloadable, and a tree that lacks ``adapter_keys`` unloadable too.

The migration reads the three switches from every system config the analysis directory stores --
``cfg_system.yaml`` at the root and every ``_generated/target_*.yaml`` -- and:

* refuses, naming the files, when those systems disagree about the selection, because one analysis
  can run only one set of adapters and picking one file's answer would silently drop a model;
* writes the list into every stored analysis config copy (``cfg_analysis.yaml`` and each member
  directory's own ``{analysis_id}.yaml``), in registration order, which is the order the three
  switches were enumerated in;
* deletes the three switches by path from ``cfg_system.yaml`` and every generated target file;
* renames each written sensitivity token (a queued ``_status/_queued/*.json`` record, whose stem is
  the rule token) from ``simulation_member_{member}_evt-{event}`` to
  ``simulation_{key}_member_{member}_evt-{event}``, one per listed key, which is DR-13's keyed
  spelling.

A tree that already carries the list and no switch plans nothing, so a second run writes nothing.
Bundles are not migrated: the bundle load refuses a layout below 35 and says so.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from hhemt.version_migration.context import MigrationContext

version_from: int = 34
version_to: int = 35
description: str = "Move the model selection from the three system toggle fields into the analysis's adapter_keys list"

#: The retired ``system_config`` switches and the adapter key each selected, in REGISTRATION order
#: (``registry.ADAPTER_MODULES``), which is the order the migrated list states.
_SWITCH_TO_KEY: tuple[tuple[str, str], ...] = (
    ("toggle_triton_model", "triton"),
    ("toggle_tritonswmm_model", "tritonswmm"),
    ("toggle_swmm_model", "swmm"),
)

#: The field the list lives on.
_LIST_FIELD = "adapter_keys"

#: The root system config and the generated per-target system configs, both written by a run.
_ROOT_SYSTEM_CONFIG = "cfg_system.yaml"
_GENERATED_SYSTEM_GLOB = "target_*.yaml"
_ROOT_ANALYSIS_CONFIG = "cfg_analysis.yaml"

#: The unkeyed sensitivity rule-token prefix of layout 34, and the keyed stem of layout 35.
_OLD_TOKEN_PREFIX = "simulation_member_"
_NEW_TOKEN_HEAD = "simulation_"


def _stored_system_configs(root: Path) -> list[Path]:
    """Every system config the analysis tree stores, root first then the generated targets."""
    paths = [root / _ROOT_SYSTEM_CONFIG]
    generated = root / "_generated"
    if generated.is_dir():
        paths.extend(sorted(generated.glob(_GENERATED_SYSTEM_GLOB)))
    return [p for p in paths if p.is_file()]


def _stored_analysis_copies(root: Path) -> list[Path]:
    """Every stored analysis config copy: the root one and each member directory's own."""
    paths: list[Path] = [root / _ROOT_ANALYSIS_CONFIG]
    members = root / "members"
    if members.is_dir():
        for member_dir in sorted(p for p in members.iterdir() if p.is_dir()):
            paths.extend(sorted(member_dir.glob("*.yaml")))
    return [p for p in paths if p.is_file()]


def _mapping(path: Path) -> dict:
    """The YAML mapping a file holds, or ``{}`` when it is absent or not a mapping."""
    if not path.is_file():
        return {}
    loaded = yaml.safe_load(path.read_text())
    return loaded if isinstance(loaded, dict) else {}


def _selection(data: dict) -> tuple[str, ...] | None:
    """The keys one system config's switches select, or None when it carries no switch at all."""
    stated = [(field, key) for field, key in _SWITCH_TO_KEY if field in data]
    if not stated:
        return None
    return tuple(key for field, key in _SWITCH_TO_KEY if data.get(field) is True or data.get(field) == "true")


def _agreeing_selection(root: Path) -> tuple[tuple[str, ...] | None, list[tuple[Path, tuple[str, ...]]]]:
    """One selection for the whole analysis, or a refusal naming the files that disagree.

    Returns ``(selection, sources)`` where ``selection`` is None when no stored system config still
    carries a switch (an already-migrated tree) and ``sources`` pairs each stating file with what it
    states. A disagreement raises, because an analysis runs ONE list and choosing a file's answer
    would drop a model the run was configured for without saying so.
    """
    sources: list[tuple[Path, tuple[str, ...]]] = []
    for path in _stored_system_configs(root):
        stated = _selection(_mapping(path))
        if stated is not None:
            sources.append((path, stated))
    if not sources:
        return None, sources
    distinct = {stated for _path, stated in sources}
    if len(distinct) > 1:
        detail = "; ".join(
            f"{path.name if path.parent == root else path} selects {list(stated)}" for path, stated in sources
        )
        raise ValueError(
            "V0035 refuses this analysis directory: the system configs it stores disagree about which models "
            f"run ({detail}). One analysis runs ONE adapter list, so align the systems' switches and re-run "
            "the migration."
        )
    return sources[0][1], sources


def _token_renames(root: Path, keys: tuple[str, ...]) -> list[tuple[Path, Path]]:
    """The (old, new) pairs for every queued sensitivity token the tree wrote at layout 34."""
    renames: list[tuple[Path, Path]] = []
    for queued_dir in sorted(root.rglob("_queued")):
        if not queued_dir.is_dir():
            continue
        for token_file in sorted(queued_dir.glob("*.json")):
            stem = token_file.stem
            if not stem.startswith(_OLD_TOKEN_PREFIX):
                continue
            rest = stem[len(_OLD_TOKEN_PREFIX) :]
            if not rest or "_evt-" not in rest:
                continue
            member, _, event = rest.partition("_evt-")
            if not member or not event:
                continue
            for key in keys:
                new_stem = f"{_NEW_TOKEN_HEAD}{key}_member_{member}_evt-{event}"
                renames.append((token_file, token_file.with_name(f"{new_stem}.json")))
    return renames


def upgrade(ctx: MigrationContext) -> None:
    """Plan the list write, the switch deletion and the token renames for one analysis directory."""
    root = Path(ctx.target_dir)
    selection, sources = _agreeing_selection(root)

    if selection is not None:
        from hhemt.config.analysis import analysis_config

        keys = list(selection)
        for copy in _stored_analysis_copies(root):
            ctx.yaml_add_field(copy, _LIST_FIELD, keys, analysis_config)
        for path, _stated in sources:
            for field, _key in _SWITCH_TO_KEY:
                ctx.yaml_remove_key(path, (field,))
        for old, new in _token_renames(root, selection):
            if new.exists():
                continue
            ctx.move_dir(old, new, merge_policy="skip")
        return

    # Already migrated: nothing carries a switch. A queued token that is still unkeyed is renamed
    # from the list the tree now states, so a tree migrated by an interrupted run converges.
    for copy in _stored_analysis_copies(root):
        stated = _mapping(copy).get(_LIST_FIELD)
        if isinstance(stated, list) and stated:
            for old, new in _token_renames(root, tuple(str(k) for k in stated)):
                if not new.exists():
                    ctx.move_dir(old, new, merge_policy="skip")
            break
