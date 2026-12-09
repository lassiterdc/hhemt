"""V0038: the five TRITON-named initial depth fields become one solver-neutral ``initial_condition`` stanza.

Layout 37 carried the initial depth raster in five ``analysis_config`` fields named for TRITON: the raster
(``_RASTER_FIELD`` below), its kind, its units, its datum offset and the depth given to a no-data cell. From layout 38
the analysis config states the same inputs as ``initial_condition: {source: supplied_raster, path, kind, units,
datum_offset, nodata_fill}`` (DR-6). ``extra="forbid"`` makes a tree that keeps any of the five spellings
unloadable.

The migration reads every analysis config copy the analysis directory stores, ``cfg_analysis.yaml`` at the root and
each member directory's own ``*.yaml``, and:

* writes the stanza from the five fields when the copy names a raster, carrying each setting the copy states and no
  other, so the stanza reproduces what the old fields did;
* deletes the five fields from the copy, so a copy that names no raster but states a setting loses the setting,
  which the old config refused to load;
* refuses, naming the copy, a raster whose kind is not stated, because the old config required the kind and the
  stanza cannot invent one.

The two discharge rasters (``TRITON_initial_qx_raster`` and ``TRITON_initial_qy_raster``) are untouched.

A tree that already carries the stanza and none of the five fields plans nothing, so a second run writes nothing.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from hhemt.version_migration.context import MigrationContext

version_from: int = 37
version_to: int = 38
description: str = "Fold the five TRITON-named initial depth fields into the analysis's initial_condition stanza"

_ROOT_ANALYSIS_CONFIG = "cfg_analysis.yaml"
_STANZA_FIELD = "initial_condition"

#: The retired raster field and the stanza key it becomes.
_RASTER_FIELD = "TRITON_initial_depth_raster"

#: The four retired setting fields, each with the stanza key it becomes, in the stanza's own key order.
_SETTING_FIELDS: tuple[tuple[str, str], ...] = (
    ("TRITON_initial_depth_raster_kind", "kind"),
    ("TRITON_initial_depth_raster_units", "units"),
    ("TRITON_initial_depth_raster_datum_offset", "datum_offset"),
    ("TRITON_initial_depth_nodata_fill", "nodata_fill"),
)

_RETIRED_FIELDS: tuple[str, ...] = (_RASTER_FIELD, *(field for field, _key in _SETTING_FIELDS))


def _stored_analysis_copies(root: Path) -> list[Path]:
    """Every stored analysis config copy: the root one and each member directory's own."""
    paths: list[Path] = [root / _ROOT_ANALYSIS_CONFIG]
    members = root / "members"
    if members.is_dir():
        for member_dir in sorted(p for p in members.iterdir() if p.is_dir()):
            paths.extend(sorted(member_dir.glob("*.yaml")))
    return [p for p in paths if p.is_file()]


def _mapping(path: Path) -> dict:
    """The YAML mapping a file holds, or ``{}`` when it is not a mapping."""
    loaded = yaml.safe_load(path.read_text())
    return loaded if isinstance(loaded, dict) else {}


def _stanza(copy: Path, data: dict) -> dict:
    """The ``supplied_raster`` stanza the copy's retired fields state, refusing a raster with no kind."""
    if data.get(_SETTING_FIELDS[0][0]) is None:
        raise ValueError(
            f"V0038 refuses {copy}: it names {_RASTER_FIELD} and states no {_SETTING_FIELDS[0][0]}. The stanza's "
            "kind has no default, because a grid of depths and a grid of elevations look the same. State "
            "'depth' or 'water_surface_elevation' and re-run the migration."
        )
    stanza: dict = {"source": "supplied_raster", "path": str(data[_RASTER_FIELD])}
    for field, key in _SETTING_FIELDS:
        if data.get(field) is not None:
            stanza[key] = data[field]
    return stanza


def upgrade(ctx: MigrationContext) -> None:
    """Plan the stanza write and the five field deletions for each stored analysis config copy."""
    from hhemt.config.analysis import analysis_config

    root = Path(ctx.target_dir)
    for copy in _stored_analysis_copies(root):
        data = _mapping(copy)
        retired = [field for field in _RETIRED_FIELDS if field in data]
        if not retired:
            continue
        if data.get(_RASTER_FIELD) is not None:
            ctx.yaml_add_field(copy, _STANZA_FIELD, _stanza(copy, data), analysis_config)
        for field in retired:
            ctx.yaml_remove_key(copy, (field,))
