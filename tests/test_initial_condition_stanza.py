"""AC-D1-1: the solver-neutral ``initial_condition`` stanza, its descriptor flag, preflight refusal and migration.

Layout 37 carried the initial depth raster in five TRITON-named analysis fields. D1 (DR-5, DR-6) folds them into one
stanza, declares in each adapter's descriptor whether it reads an initial water surface, refuses a stanza for an
adapter that does not, and moves stored configs with the V0038 migration.

Pure text, tiny arrays and tiny rasters in ``tmp_path``. No solver, no Snakemake, no compile.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
import yaml
from pydantic import ValidationError
from rasterio.transform import from_origin

# Imported at collection so the lazy import inside `triton_input_settings` costs no test time.
import hhemt.system  # noqa: F401
from hhemt.adapters import registry
from hhemt.adapters.base import Descriptor, LaunchCapabilities
from hhemt.bundle._path_policy import (
    _EXCLUDABLE_CATALOG,
    _PATH_FIELD_POLICY,
    PathPolicy,
    enumerate_path_fields,
    get_path_field,
    put_path_field,
)
from hhemt.config.analysis import SeedFromOpenWater, SuppliedRaster, analysis_config
from hhemt.config.reprex_taxonomy import field_bucket
from hhemt.exceptions import ConfigurationError
from hhemt.triton_cfg import triton_input_settings
from hhemt.validation import ValidationResult, _validate_initial_condition
from hhemt.version_migration import registry as migration_registry
from hhemt.version_migration import runner
from tests.test_triton_cfg_render import _analysis

# A 3-row, 4-column DEM, cell size 10, lower-left corner (1000, 2000). Row 0 is the NORTH row (the writer's order).
HEADER = {"ncols": 4, "nrows": 3, "xllcorner": 1000.0, "yllcorner": 2000.0, "cellsize": 10.0}
ELEVATIONS = [
    [1.0, 2.0, 3.0, 4.0],
    [5.0, 80.0, 7.0, -9999.0],
    [9.0, 10.0, 11.0, 12.0],
]
_VOLUME_LINE = re.compile(r"initial water volume loaded: (\S+) m\^3")


def _dem(tmp_path: Path) -> Path:
    """A processed-DEM text file in the writer's layout: six header lines, then the rows north to south."""
    lines = [
        f"ncols         {HEADER['ncols']}",
        f"nrows         {HEADER['nrows']}",
        f"xllcorner     {HEADER['xllcorner']}",
        f"yllcorner     {HEADER['yllcorner']}",
        f"cellsize      {HEADER['cellsize']}",
        "NODATA_value  -9999",
    ]
    lines += [" ".join(f"{v:.5f}" for v in row) for row in ELEVATIONS]
    path = tmp_path / "dem.dem"
    path.write_text("\n".join(lines) + "\n")
    return path


def _ascii_raster(tmp_path: Path, rows: list[list[float]]) -> Path:
    """An ESRI ASCII grid on the DEM's grid holding ``rows`` (north first)."""
    path = tmp_path / "supplied.asc"
    path.write_text(
        "ncols 4\nnrows 3\nxllcorner 1000.0\nyllcorner 2000.0\ncellsize 10.0\nNODATA_value -9999\n"
        + "".join(" ".join(str(v) for v in row) + "\n" for row in rows)
    )
    return path


def _tif(tmp_path: Path, name: str, rows, *, west: float = 1000.0) -> Path:
    """A GeoTIFF of water-surface elevation in meters, 3 rows by 4 columns, -9999 where there is no data."""
    path = tmp_path / name
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=3,
        width=4,
        count=1,
        dtype="float32",
        crs="EPSG:3857",
        transform=from_origin(west, 2030, 10, 10),
        nodata=-9999.0,
    ) as raster:
        raster.write(np.array(rows, dtype="float32"), 1)
    return path


def _settings(tmp_path: Path, condition, **kwargs) -> dict:
    """``triton_input_settings`` for a stand-in analysis carrying ``condition``."""
    cfg_system = SimpleNamespace(observation_points=None, dem_outside_watershed_height=90.0, dem_building_height=80.0)
    cfg_analysis = SimpleNamespace(
        TRITON_observation_interval_s=None,
        initial_condition=condition,
        TRITON_initial_qx_raster=None,
        TRITON_initial_qy_raster=None,
    )
    return triton_input_settings(
        cfg_system, cfg_analysis, dem_path=_dem(tmp_path), observation_file=tmp_path / "sim" / "obs.csv", **kwargs
    )


def _depths(settings: dict) -> list[list[float]]:
    """The value rows of the normalized depth file the cfg's ``h_infile`` names."""
    text = Path(settings["H_INFILE"]).read_text()
    return [[float(token) for token in line.split(" ")] for line in text.split("\n") if line]


def _logged_volume(capsys) -> float:
    (match,) = _VOLUME_LINE.findall(capsys.readouterr().out)
    return float(match)


def test_a_supplied_depth_raster_reaches_h_infile_and_logs_the_volume_it_loaded(tmp_path, capsys):
    """Class: the stanza replaces the five fields without changing what TRITON reads.

    Why: the normalized copy is the only thing TRITON sees, and the logged volume is what a user compares between
    adapters. What kills it: reading the five removed field names, or summing the depths without the cell area. A second
    correct implementation: computing the volume from the written file, which holds the same rounded values.
    """
    raster = _ascii_raster(tmp_path, [[0, 0, 0, 0], [0, 1.5, 0, 0], [0, 0, 0.5, 0]])
    condition = SuppliedRaster(source="supplied_raster", path=raster, kind="depth")
    settings = _settings(tmp_path, condition)
    assert _depths(settings) == [[0, 0, 0, 0], [0, 1.5, 0, 0], [0, 0, 0.5, 0]]
    assert _logged_volume(capsys) == pytest.approx(200.0)


def test_a_supplied_elevation_raster_is_converted_to_depth_against_the_dem(tmp_path, capsys):
    """Class: ``water_surface_elevation`` conversion through the stanza: units, offset, DEM subtraction, clip at 0."""
    raster = _ascii_raster(tmp_path, [[0, 0, 0, 0], [0, 0, 0, 0], [40, 40, 40, 40]])
    condition = SuppliedRaster(
        source="supplied_raster",
        path=raster,
        kind="water_surface_elevation",
        units="ft",
        datum_offset=0.0,
        nodata_fill=0.0,
    )
    settings = _settings(tmp_path, condition)
    south = _depths(settings)[2]
    assert south == pytest.approx([40 * 0.3048 - e for e in (9, 10, 11, 12)], abs=1e-5)
    assert _logged_volume(capsys) == pytest.approx(sum(south) * 100.0, rel=1e-6)


def test_a_seeded_surface_is_converted_against_the_dem_and_outside_the_polygons_starts_dry(tmp_path, capsys):
    """Class: the seeded branch. The seeded GeoTIFF holds elevations in meters with no data outside every polygon.

    Why: ADR-14 makes each reading adapter convert the shared raster against the DEM it reads, clipping at zero.
    What kills it: treating the no-data cells as elevations, or skipping the clip so the 11.5 m surface under the
    12 m ground becomes a negative depth. A second correct implementation: filling the no-data with the DEM.
    """
    seeded = _tif(tmp_path, "seeded.tif", [[-9999] * 4, [-9999] * 4, [11.5] * 4])
    condition = SeedFromOpenWater(source="seed_from_open_water", polygons=seeded, outfall_attribute="outfall")
    settings = _settings(tmp_path, condition, initial_water_surface=seeded)
    assert _depths(settings) == [[0, 0, 0, 0], [0, 0, 0, 0], [2.5, 1.5, 0.5, 0]]
    assert _logged_volume(capsys) == pytest.approx(450.0)


def test_a_seeded_stanza_with_no_seeded_raster_is_refused_and_never_read_as_a_dry_start(tmp_path):
    """Class: the scenario names no seeded product. Why: a silent dry start would be a different experiment."""
    polygons = tmp_path / "water.gpkg"
    polygons.write_text("x")
    condition = SeedFromOpenWater(source="seed_from_open_water", polygons=polygons, outfall_attribute="outfall")
    with pytest.raises(ConfigurationError, match="names no seeded initial water-surface raster"):
        _settings(tmp_path, condition)


def test_a_seeded_raster_on_another_grid_is_refused_naming_the_header_key(tmp_path):
    """Class: grid mismatch of the seeded raster, judged by the header derived from its own transform."""
    shifted = _tif(tmp_path, "shifted.tif", [[11.5] * 4] * 3, west=1010.0)
    condition = SeedFromOpenWater(source="seed_from_open_water", polygons=shifted, outfall_attribute="outfall")
    with pytest.raises(ConfigurationError, match="header key 'xllcorner'"):
        _settings(tmp_path, condition, initial_water_surface=shifted)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"kind": "water_surface_elevation"}, "initial_condition.units is required"),
        ({"kind": "water_surface_elevation", "units": "ft"}, "initial_condition.datum_offset is required"),
        ({"kind": "depth", "units": "ft"}, "initial_condition.units must be unset"),
        ({"kind": "depth", "datum_offset": 1.0}, "initial_condition.datum_offset must be unset"),
        ({"kind": "depth", "nodata_fill": -1.0}, "initial_condition.nodata_fill is -1.0"),
        ({"kind": "water_surface_elevation", "units": "m", "datum_offset": float("inf")}, "must be a finite number"),
    ],
)
def test_the_supplied_raster_keeps_the_refusals_of_the_five_fields(tmp_path, kwargs, message):
    """Class: the validation of the five TRITON-named fields' validation, now carried by the stanza."""
    raster = tmp_path / "h.asc"
    raster.write_text("x")
    with pytest.raises(ValidationError, match=re.escape(message)):
        SuppliedRaster(source="supplied_raster", path=raster, **kwargs)


def test_the_stanza_is_a_discriminated_union_on_source_and_each_old_spelling_is_refused(tmp_path):
    """Class: the analysis config's field and its refused-key table.

    What kills it: a union that picks a class by field overlap, and an old spelling that loads silently as an extra.
    """
    raster = tmp_path / "h.asc"
    raster.write_text("x")
    loaded = _analysis(tmp_path, initial_condition={"source": "supplied_raster", "path": str(raster), "kind": "depth"})
    assert isinstance(loaded.initial_condition, SuppliedRaster)
    assert _analysis(tmp_path).initial_condition is None
    for old in (
        "TRITON_initial_depth_raster",
        "TRITON_initial_depth_raster_kind",
        "TRITON_initial_depth_raster_units",
        "TRITON_initial_depth_raster_datum_offset",
        "TRITON_initial_depth_nodata_fill",
    ):
        with pytest.raises(ValidationError, match=f"'{old}' is not an analysis config field.*initial_condition"):
            _analysis(tmp_path, **{old: "m"})
    assert "TRITON_initial_qx_raster" in analysis_config.model_fields
    assert "TRITON_initial_qy_raster" in analysis_config.model_fields


def test_the_descriptor_declares_which_initial_water_sources_and_discharge_an_adapter_reads():
    """Class: DR-10's fields. The TRITON-family adapters read both sources and the discharge rasters, standalone
    SWMM reads none, the defaults read none, and a source outside the vocabulary or a non-bool flag is refused."""
    both = frozenset({"seed_from_open_water", "supplied_raster"})
    for key in ("triton", "tritonswmm", "tritonloose"):
        descriptor = registry.descriptor(key)
        assert (descriptor.initial_water_sources, descriptor.reads_initial_discharge) == (both, True), key
    swmm = registry.descriptor("swmm")
    assert (swmm.initial_water_sources, swmm.reads_initial_discharge) == (frozenset(), False)
    bare = Descriptor("x", "X", LaunchCapabilities(frozenset({"serial"})))
    assert (bare.initial_water_sources, bare.reads_initial_discharge) == (frozenset(), False)
    with pytest.raises(ValueError, match="initial_water_sources carries unknown value"):
        Descriptor("x", "X", LaunchCapabilities(frozenset({"serial"})), initial_water_sources=frozenset({"rasterr"}))
    with pytest.raises(ValueError, match="reads_initial_discharge must be a bool"):
        Descriptor("x", "X", LaunchCapabilities(frozenset({"serial"})), reads_initial_discharge="yes")


def _preflight(tmp_path, keys, condition) -> ValidationResult:
    cfg = _analysis(tmp_path, adapter_keys=keys, initial_condition=condition)
    result = ValidationResult()
    _validate_initial_condition(cfg, result)
    return result


def test_preflight_refuses_a_set_stanza_for_each_listed_adapter_that_cannot_start_from_its_source(tmp_path):
    """Class: DR-10's refusal, naming each refused key and the source; an unset stanza and a reading adapter refuse
    nothing."""
    raster = tmp_path / "h.asc"
    raster.write_text("x")
    condition = {"source": "supplied_raster", "path": str(raster), "kind": "depth"}
    refused = _preflight(tmp_path, ["triton", "swmm"], condition)
    assert [error.field for error in refused.errors] == ["analysis.initial_condition"]
    assert "'swmm'" in refused.errors[0].message and "'triton'" not in refused.errors[0].message
    assert "'supplied_raster'" in refused.errors[0].message
    assert _preflight(tmp_path, ["triton", "tritonswmm"], condition).errors == []
    assert _preflight(tmp_path, ["triton", "swmm"], None).errors == []


def test_preflight_refuses_a_discharge_raster_for_an_adapter_that_reads_no_initial_discharge(tmp_path):
    """Class: DR-10's discharge refusal. A set raster is refused for standalone SWMM only, naming the field."""
    qx = tmp_path / "qx.asc"
    qx.write_text("x")
    cfg = _analysis(tmp_path, adapter_keys=["triton", "swmm"], TRITON_initial_qx_raster=str(qx))
    result = ValidationResult()
    _validate_initial_condition(cfg, result)
    assert [error.field for error in result.errors] == ["analysis.TRITON_initial_qx_raster"]
    assert "'swmm'" in result.errors[0].message and "'triton'" not in result.errors[0].message
    clean = ValidationResult()
    _validate_initial_condition(_analysis(tmp_path, adapter_keys=["triton", "swmm"]), clean)
    assert clean.errors == []


def _stamp(root: Path, layout: int) -> None:
    stamp = {
        "layout_version": layout,
        "toolkit_version": "0.3.0",
        "created_at": "2026-01-01T00:00:00+00:00",
        "migration_history": [],
    }
    (root / "_version.json").write_text(json.dumps(stamp))


def _layout_37_tree(tmp_path: Path, **removed) -> Path:
    """A layout-37 analysis tree whose root config and one member copy carry the five removed fields."""
    root = tmp_path / "analysis"
    (root / "members" / "member_0").mkdir(parents=True)
    _stamp(root, 37)
    body = {"analysis_id": "a", "TRITON_initial_qx_raster": "/qx.asc", **removed}
    (root / "cfg_analysis.yaml").write_text(yaml.safe_dump(body, sort_keys=False))
    (root / "members" / "member_0" / "a.yaml").write_text(yaml.safe_dump(body, sort_keys=False))
    return root


def test_v0038_is_registered_and_takes_layout_37_to_38():
    (module,) = [m for m in migration_registry.discover_migrations() if m.version_to == 38]
    assert (module.version_from, module.version_to) == (37, 38)


def test_v0038_folds_the_five_fields_into_the_stanza_in_every_stored_copy_and_a_second_run_writes_nothing(tmp_path):
    """Class: the layout migration. Each copy keeps the settings it stated, loses the five spellings, keeps qx."""
    root = _layout_37_tree(
        tmp_path,
        TRITON_initial_depth_raster="/h.asc",
        TRITON_initial_depth_raster_kind="water_surface_elevation",
        TRITON_initial_depth_raster_units="ft",
        TRITON_initial_depth_raster_datum_offset=0.5,
        TRITON_initial_depth_nodata_fill=0.0,
    )
    runner.run_migration(root, target=38, apply=True)
    expected = {
        "source": "supplied_raster",
        "path": "/h.asc",
        "kind": "water_surface_elevation",
        "units": "ft",
        "datum_offset": 0.5,
        "nodata_fill": 0.0,
    }
    for copy in (root / "cfg_analysis.yaml", root / "members" / "member_0" / "a.yaml"):
        data = yaml.safe_load(copy.read_text())
        assert data["initial_condition"] == expected
        assert data["TRITON_initial_qx_raster"] == "/qx.asc"
        assert not [key for key in data if key.startswith("TRITON_initial_depth")]
    before = {p: p.read_bytes() for p in root.rglob("*.yaml")}
    runner.run_migration(root, target=38, apply=True)
    assert {p: p.read_bytes() for p in root.rglob("*.yaml")} == before


def test_v0038_states_only_the_settings_a_depth_raster_had(tmp_path):
    root = _layout_37_tree(tmp_path, TRITON_initial_depth_raster="/h.asc", TRITON_initial_depth_raster_kind="depth")
    runner.run_migration(root, target=38, apply=True)
    data = yaml.safe_load((root / "cfg_analysis.yaml").read_text())
    assert data["initial_condition"] == {"source": "supplied_raster", "path": "/h.asc", "kind": "depth"}


def test_v0038_refuses_a_raster_with_no_kind_naming_the_copy_and_changes_nothing(tmp_path):
    root = _layout_37_tree(tmp_path, TRITON_initial_depth_raster="/h.asc")
    before = {p: p.read_bytes() for p in root.rglob("*.yaml")}
    with pytest.raises(Exception, match="cfg_analysis.yaml.*TRITON_initial_depth_raster_kind"):
        runner.run_migration(root, target=38, apply=True)
    assert {p: p.read_bytes() for p in root.rglob("*.yaml")} == before


def test_the_stanza_paths_are_bundled_catalogued_and_bucketed_and_the_other_variant_gains_no_key():
    """Property: each nested path has a policy and a catalog row, the stanza is bucketed, the removed path is gone.

    Class: the bundle rewrite writes ``None`` back for a path the active variant does not have; an invented
    ``path: None`` on a seeded stanza is an extra field that the stanza refuses at the next load.
    """
    nested = ("initial_condition.path", "initial_condition.polygons")
    assert set(nested) <= set(enumerate_path_fields(analysis_config))
    for name in nested:
        assert _PATH_FIELD_POLICY[name] is PathPolicy.BUNDLE_RELATIVE_OR_NONE
        assert _EXCLUDABLE_CATALOG[name].excludable
    assert "TRITON_initial_depth_raster" not in _PATH_FIELD_POLICY
    assert field_bucket("initial_condition.path") == "experiment"
    cfg = {"initial_condition": {"source": "seed_from_open_water", "polygons": "/w.gpkg", "outfall_attribute": "o"}}
    assert get_path_field(cfg, "initial_condition.path") is None
    out = dict(cfg)
    put_path_field(out, "initial_condition.path", None)
    put_path_field(out, "initial_condition.polygons", "external/w.gpkg")
    assert out["initial_condition"] == {
        "source": "seed_from_open_water",
        "polygons": "external/w.gpkg",
        "outfall_attribute": "o",
    }
