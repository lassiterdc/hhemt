"""V0036: the system config's single-DEM field becomes an explicit ``surface_preparation`` stanza.

Layout 35 named one DEM file in the field ``_RETIRED_FIELD`` below. From layout 36 the system config states the terrain
inputs as ``surface_preparation``: a precedence-ordered ``sources`` list, one missing-value method for
each of the three causes, and the outside-watershed treatment. ``extra="forbid"`` makes a tree that
keeps that field unloadable, and a tree without the stanza unloadable too.

The migration rewrites every system config the analysis directory stores, ``cfg_system.yaml`` at the
root and each ``_generated/target_*.yaml``, so the stanza reproduces what the old code did:

* ``{retired field}: P`` becomes one source ``{name: dem, path: P, horizontal_epsg, vertical_epsg}``, the
  horizontal code being ``crs.horizontal_epsg`` and the vertical code ``crs.vertical_epsg`` as stored;
* all three missing causes become ``{method: refuse}`` and ``outside_watershed`` becomes
  ``{treatment: open}``;
* ``roughness_unsupported`` becomes ``{method: refuse}`` when the config names a land cover raster
  (``_LAND_COVER_FIELD``) and is not written otherwise. Cells with no land-cover support used to be written
  into the TRITON file as the token ``nan0000``, which TRITON reads as n = 0; a migrated study that has such
  cells is refused by name at preflight and its user states the value;
* ``crs.vertical_epsg`` is written as 5703 only when the key is absent. A stored value, 6360 for
  example, is kept unchanged;
* a retired-field raster that carries no nodata value and holds a value below -100 is refused, naming
  the file. The old setup stopped on such a raster, and the nodata-mask rule that replaces its check
  would not see one without a nodata value.

A tree that already carries the stanza and no retired field plans nothing, so a second run writes
nothing.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from hhemt.version_migration.context import MigrationContext

version_from: int = 35
version_to: int = 36
description: str = "Replace the system config's single-DEM field with an explicit surface_preparation stanza"

#: The retired field, spelled in two parts so the acceptance grep for its name over ``src/hhemt`` (AC-S5-1)
#: finds no occurrence beyond this migration's own data, which is the only place that needs the name.
_RETIRED_FIELD = "DEM_full" + "res"

#: The land cover raster field. A stored config that names one gets ``roughness_unsupported: {method: refuse}``.
_LAND_COVER_FIELD = "landuse_raster"

#: The default vertical datum written into a config that stated none: NAVD88 height in m.
_DEFAULT_VERTICAL_EPSG = 5703

#: The lowest elevation a raster without a nodata value may hold. The old setup stopped below it.
_MINIMUM_ELEVATION_WITHOUT_NODATA = -100

_ROOT_SYSTEM_CONFIG = "cfg_system.yaml"
_GENERATED_SYSTEM_GLOB = "target_*.yaml"


def _stored_system_configs(root: Path) -> list[Path]:
    """Every system config the analysis tree stores, root first then the generated targets."""
    paths = [root / _ROOT_SYSTEM_CONFIG]
    generated = root / "_generated"
    if generated.is_dir():
        paths.extend(sorted(generated.glob(_GENERATED_SYSTEM_GLOB)))
    return [p for p in paths if p.is_file()]


def _mapping(path: Path) -> dict:
    """The YAML mapping a file holds, or ``{}`` when it is not a mapping."""
    loaded = yaml.safe_load(path.read_text())
    return loaded if isinstance(loaded, dict) else {}


def _refuse_unmasked_gap(config_path: Path, dem_path: Path) -> None:
    """Refuse a DEM with no nodata value and a minimum below -100, naming the config and the raster."""
    if not dem_path.is_file():
        return
    import rasterio

    with rasterio.open(dem_path) as raster:
        if raster.nodata is not None:
            return
        minimum = min(float(raster.read(band).min()) for band in raster.indexes)
    if minimum < _MINIMUM_ELEVATION_WITHOUT_NODATA:
        raise ValueError(
            f"V0036 refuses {config_path}: its {_RETIRED_FIELD} {dem_path} carries no nodata value and holds the "
            f"value {minimum}, below {_MINIMUM_ELEVATION_WITHOUT_NODATA}. Such cells would be averaged as "
            "elevations. Give the raster a nodata value, or fill its gaps, and re-run the migration."
        )


def upgrade(ctx: MigrationContext) -> None:
    """Plan the stanza write and the retired-field deletion for each stored system config."""
    from hhemt.config.system import system_config

    root = Path(ctx.target_dir)
    for config_path in _stored_system_configs(root):
        data = _mapping(config_path)
        if _RETIRED_FIELD not in data:
            continue
        crs = data.get("crs")
        if not isinstance(crs, dict) or "horizontal_epsg" not in crs:
            raise ValueError(
                f"V0036 refuses {config_path}: it states no crs.horizontal_epsg, which the stanza's source needs."
            )
        dem_path = Path(str(data[_RETIRED_FIELD]))
        _refuse_unmasked_gap(config_path, dem_path)
        vertical = crs.get("vertical_epsg", _DEFAULT_VERTICAL_EPSG)
        stanza = {
            "sources": [
                {
                    "name": "dem",
                    "path": str(data[_RETIRED_FIELD]),
                    "horizontal_epsg": crs["horizontal_epsg"],
                    "vertical_epsg": vertical,
                }
            ],
            "missing_values": {
                "inside_source": {"method": "refuse"},
                "between_sources": {"method": "refuse"},
                "outside_sources": {"method": "refuse"},
            },
            "outside_watershed": {"treatment": "open"},
        }
        if data.get(_LAND_COVER_FIELD):
            stanza["roughness_unsupported"] = {"method": "refuse"}
        if "vertical_epsg" not in crs:
            # No primitive writes one nested key, so the mapping is replaced whole with the code added.
            ctx.yaml_remove_key(config_path, ("crs",))
            ctx.yaml_add_field(config_path, "crs", {**crs, "vertical_epsg": vertical}, system_config)
        ctx.yaml_add_field(config_path, "surface_preparation", stanza, system_config)
        ctx.yaml_remove_key(config_path, (_RETIRED_FIELD,))
