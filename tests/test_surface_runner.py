"""Aggregation, watershed, roughness, provenance and pinned surface fixtures.

Generate the checked-in baseline with:
  python tests/test_surface_runner.py --generate-goldens
The generator executes the actual 4ee0d63f preparation/writer methods on
synthetic DEM and land-cover inputs; normal tests never regenerate expected files.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from pydantic import ValidationError
from rasterio.transform import from_origin
from shapely.geometry import box

from hhemt.adapters._triton_family import write_triton_grid
from hhemt.exceptions import ConfigurationError
from hhemt.surface.aggregate import read_product, to_prepared_grid, write_product
from hhemt.surface.config import SurfacePreparation
from hhemt.surface.ingest import load_source
from hhemt.surface.locator import SurfaceProducts
from hhemt.surface.merge import merge_sources
from hhemt.surface.missing import treat_missing
from hhemt.surface.outside_watershed import apply
from hhemt.surface.record import SurfaceRecord
from hhemt.surface.roughness import build
from hhemt.surface.runner import checksum, input_record, prepare_surface_from, record_stage

GOLDEN_ROOT = Path(__file__).parent / "fixtures" / "surface_golden"
LEGACY_PIN = "4ee0d63f"
#: The roughness a wholly-outside-anchor target cell is given, in place of the pinned writer's ``nan0000`` token.
OUTSIDE_CONSTANT = 0.015


def write_raster(path, values, transform, dtype="float64", nodata=-9999):
    values = np.asarray(values, dtype=dtype)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype=dtype,
        crs="EPSG:3857",
        transform=transform,
        nodata=nodata,
    ) as raster:
        raster.write(values, 1)


def config(tmp_path, values=None, *, left=0, target=2, cols=2, rows=1, outside="refuse"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    write_raster(
        tmp_path / "dem.tif", values if values is not None else [[1, 3, 5, 7], [1, 3, 5, 7]], from_origin(left, 2, 1, 1)
    )
    return SimpleNamespace(
        system_directory=tmp_path / "system",
        crs=SimpleNamespace(horizontal_epsg=3857, vertical_epsg=5703),
        target_dem_resolution=target,
        processed_xllcorner=0,
        processed_yllcorner=0,
        ncols=cols,
        nrows=rows,
        toggle_use_constant_mannings=True,
        surface_preparation=SurfacePreparation(
            sources=[
                {
                    "name": "dem",
                    "path": tmp_path / "dem.tif",
                    "horizontal_epsg": 3857,
                    "vertical_epsg": 5703,
                    "data_year": "2020/2020",
                }
            ],
            missing_values={
                "inside_source": {"method": "refuse"},
                "between_sources": {"method": "refuse"},
                "outside_sources": {
                    "method": outside,
                    **({"value": -9999} if outside == "fill_after_aggregation" else {}),
                },
            },
            outside_watershed={"treatment": "open"},
        ),
    )


def native(cfg):
    products = SurfaceProducts.for_system(cfg)
    merged = merge_sources([load_source(cfg.surface_preparation.sources[0], cfg)], products)
    treat_missing(merged, cfg.surface_preparation.missing_values)
    return merged, products


def test_terrain_uses_one_average_call_and_preserves_dtype(tmp_path, monkeypatch):
    import rioxarray.raster_array
    from rasterio.enums import Resampling

    cfg = config(tmp_path)
    merged, products = native(cfg)
    original = rioxarray.raster_array.RasterArray.reproject
    calls = []

    def spy(self, *args, **kwargs):
        calls.append(kwargs)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(rioxarray.raster_array.RasterArray, "reproject", spy)
    result = to_prepared_grid(merged, products)
    np.testing.assert_array_equal(result.values, [[2, 6]])
    assert result.dtype == np.float64
    assert len(calls) == 1
    assert calls[0]["resampling"] == Resampling.average
    assert result.rio.transform() == from_origin(0, 2, 2, 2)


@pytest.mark.parametrize("left,expected", [(0, [10, -9999]), (0.25, [10, 10])])
def test_deferred_fill_happens_after_masked_average(tmp_path, left, expected):
    cfg = config(tmp_path, [[10, 10], [10, 10]], left=left, outside="fill_after_aggregation")
    merged, products = native(cfg)
    np.testing.assert_array_equal(to_prepared_grid(merged, products).values, [expected])


def test_masked_target_stays_missing_without_deferred_fill(tmp_path):
    cfg = config(tmp_path, [[10, 10], [10, 10]], outside="mask")
    merged, products = native(cfg)
    result = to_prepared_grid(merged, products)
    assert result.values[0, 0] == 10
    assert np.isnan(result.values[0, 1])
    write_product(result, products.dem)
    with rasterio.open(products.dem) as raster:
        assert raster.nodata is None
        assert raster.read(1, masked=True).mask[0, 1]
        assert raster.dtypes == ("float64",)


def test_bathtub_burns_target_centres_only_after_average(tmp_path):
    cfg = config(tmp_path)
    polygon = tmp_path / "watershed.gpkg"
    gpd.GeoDataFrame(geometry=[box(0, 0, 1.1, 2)], crs="EPSG:3857").to_file(polygon)
    cfg.watershed_gis_polygon = polygon
    cfg.surface_preparation.outside_watershed = {"treatment": "bathtub", "wall_elevation": 90}
    cfg.surface_preparation = SurfacePreparation.model_validate(cfg.surface_preparation.model_dump())
    merged, products = native(cfg)
    aggregated = to_prepared_grid(merged, products)
    np.testing.assert_array_equal(apply(aggregated, cfg).values, [[2, 90]])
    np.testing.assert_array_equal(aggregated.values, [[2, 6]])


def test_open_treatment_is_exact_noop(tmp_path):
    cfg = config(tmp_path)
    merged, products = native(cfg)
    array = to_prepared_grid(merged, products)
    assert apply(array, cfg) is array


def with_unsupported(cfg, policy):
    """``cfg`` with its stanza's ``roughness_unsupported`` set to ``policy`` (a mapping, or None for unstated)."""
    cfg.surface_preparation = SurfacePreparation(
        **{**cfg.surface_preparation.model_dump(), "roughness_unsupported": policy}
    )


def configure_roughness(cfg, tmp_path, classes, overrides=None, unsupported=None):
    cfg.toggle_use_constant_mannings = False
    cfg.landuse_raster = tmp_path / "landuse.tif"
    cfg.landuse_lookup_file = tmp_path / "lookup.csv"
    cfg.landuse_raster_data_year = cfg.landuse_lookup_data_year = "2020/2020"
    cfg.landuse_lookup_class_id_colname = "class_id"
    cfg.landuse_lookup_mannings_colname = "n_value"
    cfg.landuse_class_mannings_overrides = overrides
    write_raster(cfg.landuse_raster, classes, from_origin(0, 2, 1, 1), dtype="int32", nodata=0)
    pd.DataFrame({"class_id": [1, 2], "n_value": [0.015, 0.035]}).to_csv(cfg.landuse_lookup_file, index=False)
    with_unsupported(cfg, unsupported if unsupported is not None else {"method": "refuse"})


def test_unmapped_class_refused_and_explicit_override_used(tmp_path):
    cfg = config(tmp_path)
    configure_roughness(cfg, tmp_path, [[1, 99, 2, 2], [1, 99, 2, 2]])
    merged, products = native(cfg)
    with pytest.raises(ConfigurationError, match="Unmapped land cover classes.*99"):
        build(cfg, merged, products)
    cfg.landuse_class_mannings_overrides = {99: 0.08, 2: 0.04}
    roughness = build(cfg, merged, products)
    np.testing.assert_allclose(roughness.values, [[0.0475, 0.04]], rtol=0, atol=1e-10)
    assert roughness.dtype == np.float64


def test_a_land_cover_raster_without_roughness_unsupported_is_refused_before_any_read(tmp_path):
    cfg = config(tmp_path)
    configure_roughness(cfg, tmp_path, [[1, 1, 2, 2], [1, 1, 2, 2]])
    merged, products = native(cfg)
    with_unsupported(cfg, None)
    with pytest.raises(ConfigurationError, match="roughness_unsupported is required"):
        build(cfg, merged, products)


@pytest.mark.parametrize(
    "policy",
    [{"method": "constant", "value": 0}, {"method": "constant", "value": -0.01}, {"method": "constant"}],
    ids=["zero", "negative", "no-value"],
)
def test_a_constant_unsupported_roughness_needs_a_positive_value(tmp_path, policy):
    cfg = config(tmp_path)
    with pytest.raises(ValidationError):
        with_unsupported(cfg, policy)


def test_a_refuse_unsupported_roughness_takes_no_value(tmp_path):
    cfg = config(tmp_path)
    with pytest.raises(ValidationError):
        with_unsupported(cfg, {"method": "refuse", "value": 0.015})


def _grid(values):
    values = np.asarray(values, dtype="float64")
    ys = np.arange(values.shape[0], 0, -1) - 0.5
    xs = np.arange(values.shape[1]) + 0.5
    return xr.DataArray(values, dims=("y", "x"), coords={"y": ys, "x": xs})


def test_write_triton_grid_refuses_a_nan_cell_naming_the_file_and_the_count(tmp_path):
    target = tmp_path / "mannings.dem"
    with pytest.raises(ConfigurationError, match=r"2 NaN cell\(s\).*mannings\.dem"):
        write_triton_grid(_grid([[0.015, np.nan], [np.nan, 0.03]]), target)
    assert not target.exists()


def test_write_triton_grid_refuses_a_masked_cell_read_from_a_raster_file(tmp_path):
    import rioxarray

    write_raster(tmp_path / "dem.tif", [[1, -9999], [3, 4]], from_origin(0, 2, 1, 1))
    with rioxarray.open_rasterio(tmp_path / "dem.tif", masked=True) as raster:
        assert raster.ndim == 3 and np.isnan(raster.values).sum() == 1
        with pytest.raises(ConfigurationError, match=r"1 NaN cell\(s\)"):
            write_triton_grid(raster, tmp_path / "elevation.dem", header=True)
    assert not (tmp_path / "elevation.dem").exists()


def test_write_triton_grid_header_names_the_nodata_value_and_fills_nothing(tmp_path):
    raster = _grid([[1.0, 2.0], [3.0, 4.0]]).rio.write_crs("EPSG:3857")
    write_triton_grid(raster, tmp_path / "elevation.dem", nodata_header=-1, header=True)
    lines = (tmp_path / "elevation.dem").read_text().splitlines()
    assert lines[5].split() == ["NODATA_value", "-1"]
    assert [row.split() for row in lines[6:]] == [["1.00000", "2.00000"], ["3.00000", "4.00000"]]
    with pytest.raises(TypeError):
        write_triton_grid(raster, tmp_path / "x.dem", fill_value=-9999)


def test_constant_manning_needs_no_landcover_read_or_product(tmp_path):
    cfg = config(tmp_path)
    merged, products = native(cfg)
    assert build(cfg, merged, products) is None
    assert not products.roughness.exists()


def test_provenance_records_real_inputs_year_origins_and_outputs(tmp_path):
    cfg = config(tmp_path)
    merged, products = native(cfg)
    write_product(to_prepared_grid(merged, products), products.dem)
    path = cfg.surface_preparation.sources[0].path
    supplied = input_record("dem", path, "elevation", horizontal_epsg=3857, vertical_epsg=5703, data_year="2020/2021")
    read = input_record("dem", path, "elevation", metadata={"data_year": "2018"})
    unknown = input_record("dem", path, "elevation", data_year="unknown")
    absent = input_record("dem", path, "elevation")
    assert [item.data_year_origin for item in (supplied, read, unknown, absent)] == [
        "supplied",
        "read",
        "unknown",
        "absent",
    ]
    first = record_stage(products, "ingest", inputs=[supplied], operations=[{"op": "load", "params": {}}], outputs={})
    second = record_stage(
        products,
        "aggregate",
        inputs=[read],
        operations=[{"op": "average", "params": {}}],
        outputs={"dem": products.dem},
    )
    assert [stage.stage for stage in second.stages] == ["ingest", "aggregate"]
    assert first.stages[0].inputs[0].sha256 == checksum(path)
    assert second.stages[-1].outputs[0].sha256 == checksum(products.dem)
    assert SurfaceRecord.read(products.record) == second


def _legacy_class():
    """Compile the pin's actual preparation methods and module helper functions."""
    from hhemt import system as current

    source = subprocess.run(
        ["git", "show", f"{LEGACY_PIN}:src/hhemt/system.py"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout
    tree = ast.parse(source)
    system_class = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "TRITONSWMM_system"
    )
    methods = {
        "create_dem_for_TRITON",
        "create_mannings_file_for_TRITON",
        "_coarsen_dem",
        "_create_mannings_raster",
        "_create_mannings_raster_matching_dem",
        "_validate_and_log_dem_crs",
        "_write_raster_formatted_for_TRITON",
        "_write_raster",
    }
    selected = [node for node in system_class.body if isinstance(node, ast.FunctionDef) and node.name in methods]
    assert {node.name for node in selected} == methods
    cls = ast.ClassDef(name="PinnedSystem", bases=[], keywords=[], body=selected, decorator_list=[])
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    nodes += [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_ROW_BLOCK_SIZE" for target in node.targets)
    ]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    # The pin's module-level helpers use these names, which the current module no longer imports.
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin

    namespace = {**vars(current), "Resampling": Resampling, "from_origin": from_origin}
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[future, *nodes, cls], type_ignores=[])),
            f"{LEGACY_PIN}:src/hhemt/system.py",
            "exec",
        ),
        namespace,
    )
    return namespace["PinnedSystem"], source


def generate_goldens():
    """Explicit fixture generation; this is never run during normal tests."""
    import hashlib
    import tempfile

    from hhemt.log import TRITONSWMM_system_log
    from hhemt.synthetic_model._build import SyntheticModelParams
    from hhemt.synthetic_model.geometry import build_dem
    from hhemt.synthetic_model.landuse import build_landuse, build_lookup

    legacy_class, legacy_source = _legacy_class()
    for variant in ("aligned", "offset", "outside", "boundary_crossing", "float64"):
        directory = GOLDEN_ROOT / variant
        directory.mkdir(parents=True, exist_ok=True)
        params = SyntheticModelParams(
            xllcorner=0.25 if variant == "offset" else 0, yllcorner=0.25 if variant == "offset" else 0
        )
        if variant in {"aligned", "offset"}:
            build_dem(params, directory / "dem.tif")
            build_landuse(params, directory / "landuse.tif")
            resolution, rows, cols = 20.0, 15, 8
        else:
            left = 0.25 if variant == "boundary_crossing" else 0
            values = [[1234.123456] * 2] * 2 if variant == "float64" else [[10, 10], [10, 10]]
            size = len(values)
            write_raster(directory / "dem.tif", values, from_origin(left, size, 1, 1))
            write_raster(
                directory / "landuse.tif", np.ones((size, size)), from_origin(left, size, 1, 1), dtype="int32", nodata=0
            )
            resolution, rows, cols = (1.0, 2, 2) if variant == "float64" else (2.0, 1, 2)
        build_lookup(params, directory / "lookup.csv")
        descriptor = dict(
            target_dem_resolution=resolution,
            processed_xllcorner=0.0,
            processed_yllcorner=0.0,
            nrows=rows,
            ncols=cols,
            landuse_lookup_class_id_colname="landuse_class_id",
            landuse_lookup_mannings_colname="mannings",
        )
        cfg = SimpleNamespace(
            **descriptor,
            DEM_fullres=directory / "dem.tif",
            landuse_raster=directory / "landuse.tif",
            landuse_lookup_file=directory / "lookup.csv",
            crs=SimpleNamespace(horizontal_epsg=3857, vertical_epsg=5703),
        )
        instance = legacy_class.__new__(legacy_class)
        instance.cfg_system = cfg
        instance.sys_paths = SimpleNamespace(
            dem_processed=directory / "elevation.dem", mannings_processed=directory / "mannings.dem"
        )
        with tempfile.TemporaryDirectory() as temporary:
            instance.log = TRITONSWMM_system_log(logfile=Path(temporary) / "pinned_log.json")
            instance.create_dem_for_TRITON(overwrite_outputs_if_already_created=True)
            instance.create_mannings_file_for_TRITON(overwrite_outputs_if_already_created=True)
        (directory / "config.json").write_text(json.dumps(descriptor, indent=2) + "\n")
    (GOLDEN_ROOT / "provenance.json").write_text(
        json.dumps(
            {
                "legacy_commit": LEGACY_PIN,
                "legacy_module_sha256": hashlib.sha256(legacy_source.encode()).hexdigest(),
                "producer_methods": ["create_dem_for_TRITON", "create_mannings_file_for_TRITON"],
                "synthetic_inputs": [
                    "hhemt.synthetic_model.geometry.build_dem",
                    "hhemt.synthetic_model.landuse.build_landuse",
                ],
                "additional_inputs": "two float64 anchor-beyond-bounds variants and one float64 precision probe",
            },
            indent=2,
        )
        + "\n"
    )


def legacy_normalised(variant, text):
    """The one normalisation: the wholly-outside-anchor pinned token beginning ``nan`` becomes the stated constant."""
    if variant != "outside":
        return text
    return re.sub(r"nan\S*", f"{OUTSIDE_CONSTANT:.5f}", text)


def golden_cfg(tmp_path, variant, unsupported):
    directory = GOLDEN_ROOT / variant
    settings = json.loads((directory / "config.json").read_text())
    return SimpleNamespace(
        **settings,
        system_directory=tmp_path / "system",
        crs=SimpleNamespace(horizontal_epsg=3857, vertical_epsg=5703),
        toggle_use_constant_mannings=False,
        landuse_class_mannings_overrides=None,
        landuse_raster=directory / "landuse.tif",
        landuse_lookup_file=directory / "lookup.csv",
        landuse_raster_data_year="2020/2020",
        landuse_lookup_data_year="2020/2020",
        surface_preparation=SurfacePreparation(
            sources=[
                {
                    "name": "dem",
                    "path": directory / "dem.tif",
                    "horizontal_epsg": 3857,
                    "vertical_epsg": 5703,
                    "data_year": "2020/2020",
                }
            ],
            missing_values={
                "inside_source": {"method": "refuse"},
                "between_sources": {"method": "refuse"},
                "outside_sources": {"method": "fill_after_aggregation", "value": -9999},
            },
            outside_watershed={"treatment": "open"},
            roughness_unsupported=unsupported,
        ),
    )


@pytest.mark.parametrize("variant", ["aligned", "offset", "outside", "boundary_crossing", "float64"])
def test_prepared_surface_written_as_triton_grids_matches_pinned_golden_bytes(tmp_path, variant):
    directory = GOLDEN_ROOT / variant
    cfg = golden_cfg(tmp_path, variant, {"method": "constant", "value": OUTSIDE_CONSTANT})
    products = SurfaceProducts.for_system(cfg)
    record = prepare_surface_from(cfg.surface_preparation, cfg, products, overwrite=True)
    assert [stage.stage for stage in record.stages] == ["ingest", "merge", "aggregate", "roughness"]
    write_triton_grid(read_product(products.dem), tmp_path / "elevation.dem", header=True)
    write_triton_grid(read_product(products.roughness), tmp_path / "mannings.dem")
    for name in ("elevation.dem", "mannings.dem"):
        produced = (tmp_path / name).read_bytes()
        assert b"nan" not in produced
        pinned = (directory / name).read_text()
        assert produced == legacy_normalised(variant, pinned).encode(), name


def test_only_wholly_outside_golden_holds_a_nan_token():
    for variant in ("aligned", "offset", "boundary_crossing", "float64"):
        for name in ("elevation.dem", "mannings.dem"):
            assert "nan" not in (GOLDEN_ROOT / variant / name).read_text()
    assert "nan0000" in (GOLDEN_ROOT / "outside" / "mannings.dem").read_text()


def test_the_wholly_outside_roughness_is_refused_under_refuse_naming_the_unsupported_cell_count(tmp_path):
    pinned_cells = (GOLDEN_ROOT / "outside" / "mannings.dem").read_text().split()
    expected = sum(token.startswith("nan") for token in pinned_cells)
    cfg = golden_cfg(tmp_path, "outside", {"method": "refuse"})
    products = SurfaceProducts.for_system(cfg)
    with pytest.raises(ConfigurationError, match=rf"{expected} target cell\(s\) have no land-cover support"):
        prepare_surface_from(cfg.surface_preparation, cfg, products, overwrite=True)
    assert not products.roughness.exists()


def test_the_wholly_outside_roughness_under_a_constant_keeps_every_numeric_cell_and_fills_the_nan_cell(tmp_path):
    cfg = golden_cfg(tmp_path, "outside", {"method": "constant", "value": OUTSIDE_CONSTANT})
    products = SurfaceProducts.for_system(cfg)
    prepare_surface_from(cfg.surface_preparation, cfg, products, overwrite=True)
    write_triton_grid(read_product(products.roughness), tmp_path / "mannings.dem")
    produced = (tmp_path / "mannings.dem").read_text().split()
    pinned = (GOLDEN_ROOT / "outside" / "mannings.dem").read_text().split()
    assert len(produced) == len(pinned)
    assert any(token.startswith("nan") for token in pinned), "the pinned file must hold the legacy nan cell"
    for new, old in zip(produced, pinned, strict=True):
        assert new == (f"{OUTSIDE_CONSTANT:.5f}" if old.startswith("nan") else old)
    assert not any(token.startswith("nan") for token in produced)


def test_the_norfolk_template_states_roughness_unsupported_because_it_configures_a_land_cover_raster():
    import yaml

    template = Path(__file__).parent.parent / "test_data" / "norfolk_coastal_flooding" / "template_system_config.yaml"
    settings = yaml.safe_load(template.read_text())
    assert settings["landuse_raster"] and settings["toggle_use_constant_mannings"] is False
    stanza = SurfacePreparation.model_validate(settings["surface_preparation"])
    assert stanza.roughness_unsupported is not None, "roughness.build refuses a land cover system that omits it"
    cfg = SimpleNamespace(toggle_use_constant_mannings=False, surface_preparation=stanza)
    # With the field stated the builder gets past its required-field refusal and stops only on the absent products.
    with pytest.raises(AttributeError):
        build(cfg, None, None)


def test_the_test_case_builder_stanza_carries_the_policy_it_is_given():
    from tests.fixtures.surface_stanza import surface_stanza

    stanza = surface_stanza("dem.tif", roughness_unsupported={"method": "refuse"})
    assert SurfacePreparation.model_validate(stanza).roughness_unsupported.method == "refuse"
    assert "roughness_unsupported" not in surface_stanza("dem.tif")


if __name__ == "__main__" and sys.argv[1:] == ["--generate-goldens"]:
    generate_goldens()
