"""AC-S5-1 / AC-S5-2: V0036 turns the system config's ``DEM_fullres`` into an explicit ``surface_preparation`` stanza.

Layout 35 named one DEM file. The migration rewrites ``cfg_system.yaml`` and every ``_generated/target_*.yaml`` of
a stored analysis tree to a one-source stanza that reproduces today's result, and it keeps or fills the vertical
CRS code the way the developer ruled (G2 Q2): an explicit value is kept unchanged and only an absent one becomes 5703.

Every tree here is a few YAML files and one tiny raster in ``tmp_path``. No solver, no Snakemake.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import rasterio
import yaml
from rasterio.transform import from_origin

from hhemt.version_migration import registry, runner
from hhemt.version_migration.exceptions import MigrationConflictError

_REPO = Path(__file__).resolve().parent.parent
_MIGRATION_ID = "V0036__surface_preparation_stanza"


def _stamp(root: Path, layout: int) -> None:
    (root / "_version.json").write_text(
        json.dumps(
            {
                "layout_version": layout,
                "toolkit_version": "0.3.0",
                "created_at": "2026-01-01T00:00:00+00:00",
                "migration_history": [],
            }
        )
    )


def _dem(path: Path, *, nodata: float | None, low: float = 1.0) -> Path:
    """A 2 x 2 float32 raster whose lowest value is ``low`` and whose nodata value is ``nodata`` (or none)."""
    values = np.array([[low, 2.0], [3.0, 4.0]], dtype="float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="float32",
        crs="EPSG:3857",
        transform=from_origin(0, 2, 1, 1),
        nodata=nodata,
    ) as raster:
        raster.write(values, 1)
    return path


def _tree(
    tmp_path: Path, crs: dict, *, dem: Path | None = None, name: str = "analysis", extra: dict | None = None
) -> Path:
    """A layout-35 analysis tree whose root system config and one generated target config carry ``DEM_fullres``."""
    root = tmp_path / name
    (root / "_generated").mkdir(parents=True)
    _stamp(root, 35)
    dem = dem if dem is not None else _dem(tmp_path / f"{name}_dem.tif", nodata=-9999.0)
    for path in (root / "cfg_system.yaml", root / "_generated" / "target_0.yaml"):
        path.write_text(
            yaml.safe_dump(
                {"DEM_fullres": str(dem), "crs": dict(crs), "target_dem_resolution": 10.0, **(extra or {})},
                sort_keys=False,
            )
        )
    return root


def _migrate(root: Path):
    return runner.run_migration(root, target=36, apply=True)


def _files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_v0036_is_registered_and_takes_layout_35_to_36():
    (module,) = [m for m in registry.discover_migrations() if m.version_to == 36]
    assert (module.version_from, module.version_to) == (35, 36)


@pytest.mark.parametrize(
    ("crs", "expected_vertical"),
    [
        ({"horizontal_epsg": 3857, "vertical_epsg": 6360}, 6360),
        ({"horizontal_epsg": 3857, "vertical_epsg": 5703}, 5703),
        ({"horizontal_epsg": 3857}, 5703),
    ],
    ids=["explicit-6360-kept", "explicit-5703-kept", "absent-becomes-5703"],
)
def test_the_vertical_code_is_kept_when_stated_and_written_only_when_absent(tmp_path, crs, expected_vertical):
    root = _tree(tmp_path, crs)
    dem = yaml.safe_load((root / "cfg_system.yaml").read_text())["DEM_fullres"]

    result = _migrate(root)

    assert result.migrations_applied == [_MIGRATION_ID]
    for path in (root / "cfg_system.yaml", root / "_generated" / "target_0.yaml"):
        data = yaml.safe_load(path.read_text())
        assert "DEM_fullres" not in data
        assert data["crs"] == {"horizontal_epsg": 3857, "vertical_epsg": expected_vertical}
        assert data["target_dem_resolution"] == 10.0, "an unrelated key is untouched"
        assert data["surface_preparation"] == {
            "sources": [{"name": "dem", "path": dem, "horizontal_epsg": 3857, "vertical_epsg": expected_vertical}],
            "missing_values": {
                "inside_source": {"method": "refuse"},
                "between_sources": {"method": "refuse"},
                "outside_sources": {"method": "refuse"},
            },
            "outside_watershed": {"treatment": "open"},
        }


@pytest.mark.parametrize("config_name", ["cfg_system.yaml", "_generated/target_0.yaml"])
def test_a_config_naming_a_land_cover_raster_gets_roughness_unsupported_refuse(tmp_path, config_name):
    root = _tree(tmp_path, {"horizontal_epsg": 3857}, extra={"landuse_raster": str(tmp_path / "landuse.tif")})

    _migrate(root)

    stanza = yaml.safe_load((root / config_name).read_text())["surface_preparation"]
    assert stanza["roughness_unsupported"] == {"method": "refuse"}


def test_a_config_naming_no_land_cover_raster_gets_no_roughness_unsupported_field(tmp_path):
    root = _tree(tmp_path, {"horizontal_epsg": 3857}, extra={"landuse_raster": None})

    _migrate(root)

    for path in (root / "cfg_system.yaml", root / "_generated" / "target_0.yaml"):
        assert "roughness_unsupported" not in yaml.safe_load(path.read_text())["surface_preparation"]


def test_a_nodata_less_dem_with_a_minimum_below_minus_100_is_refused_naming_the_file(tmp_path):
    bad = _dem(tmp_path / "gappy_dem.tif", nodata=None, low=-9999.0)
    root = _tree(tmp_path, {"horizontal_epsg": 3857}, dem=bad)

    with pytest.raises(MigrationConflictError) as refused:
        _migrate(root)

    assert str(bad) in str(refused.value)
    assert "DEM_fullres" in yaml.safe_load((root / "cfg_system.yaml").read_text()), "a refusal changes nothing"


def test_a_dem_with_a_nodata_value_or_a_high_minimum_is_not_refused(tmp_path):
    masked = _dem(tmp_path / "masked_dem.tif", nodata=-9999.0, low=-9999.0)
    assert _migrate(_tree(tmp_path, {"horizontal_epsg": 3857}, dem=masked, name="masked")).migrations_applied == [
        _MIGRATION_ID
    ]
    shallow = _dem(tmp_path / "shallow_dem.tif", nodata=None, low=-99.0)
    assert _migrate(_tree(tmp_path, {"horizontal_epsg": 3857}, dem=shallow, name="shallow")).migrations_applied == [
        _MIGRATION_ID
    ]


def test_a_second_run_plans_nothing_and_changes_no_byte(tmp_path):
    root = _tree(tmp_path, {"horizontal_epsg": 3857})
    _migrate(root)
    after_first = _files(root)

    again = _migrate(root)

    assert again.migrations_applied == []
    assert _files(root) == after_first


def test_a_tree_that_already_carries_the_stanza_plans_nothing(tmp_path):
    root = tmp_path / "migrated"
    root.mkdir()
    _stamp(root, 35)
    stanza = {
        "sources": [{"name": "dem", "path": "x.tif", "horizontal_epsg": 3857, "vertical_epsg": 5703}],
        "missing_values": {c: {"method": "refuse"} for c in ("inside_source", "between_sources", "outside_sources")},
        "outside_watershed": {"treatment": "open"},
    }
    (root / "cfg_system.yaml").write_text(
        yaml.safe_dump({"surface_preparation": stanza, "crs": {"horizontal_epsg": 3857, "vertical_epsg": 6360}})
    )
    before = (root / "cfg_system.yaml").read_bytes()

    _migrate(root)

    assert (root / "cfg_system.yaml").read_bytes() == before


def test_a_config_with_no_horizontal_code_is_refused_naming_the_file(tmp_path):
    root = _tree(tmp_path, {"vertical_epsg": 5703})

    with pytest.raises(MigrationConflictError, match="cfg_system.yaml"):
        _migrate(root)


def test_dem_fullres_occurs_nowhere_under_src_and_the_replaced_functions_are_defined_nowhere():
    """AC-S5-1's source criterion, read from the files rather than from a recollection of them."""
    grep = subprocess.run(
        ["grep", "-rn", "--include=*.py", "DEM_fullres", str(_REPO / "src" / "hhemt")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert grep.stdout == "", grep.stdout
    deleted = (
        "create_dem_for_TRITON",
        "create_mannings_file_for_TRITON",
        "_coarsen_dem",
        "_create_mannings_raster",
        "_create_mannings_raster_matching_dem",
        "spatial_resampling",
        "coarsen_georaster",
        "compute_grid_resolution",
        "_write_raster_formatted_for_TRITON",
        "_write_raster",
        "triton_grid_header",
        "write_triton_ascii_grid",
        "read_triton_grid_header",
    )
    defined = [
        f"{path.relative_to(_REPO)}:{name}"
        for path in (_REPO / "src" / "hhemt").rglob("*.py")
        for name in deleted
        if re.search(rf"^\s*def {re.escape(name)}\(", path.read_text(), re.MULTILINE)
    ]
    # The TRITON family module is the one new home of the three formatter helpers.
    defined = [d for d in defined if not d.startswith("src/hhemt/adapters/_triton_family.py:")]
    assert defined == [], defined
    family = (_REPO / "src" / "hhemt" / "adapters" / "_triton_family.py").read_text()
    for name in ("triton_grid_header", "write_triton_ascii_grid", "read_triton_grid_header"):
        assert f"def {name}(" in family, f"the one home of {name}"
    system_py = (_REPO / "src" / "hhemt" / "system.py").read_text()
    for name in deleted:
        assert f"def {name}(" not in system_py, f"system.py still defines {name}"
