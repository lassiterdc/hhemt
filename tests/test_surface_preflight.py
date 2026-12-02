"""Preflight refusals that read the surface sources, and the printed missing-cell audit (DR-3, DR-4, DR-5, DR-9)."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pyproj
import pytest
import rasterio
from rasterio.transform import from_origin

import hhemt.surface.merge as merge_module
from hhemt import validation
from hhemt.adapters import base, registry
from hhemt.surface.config import SurfacePreparation, SurfaceSource
from hhemt.surface.locator import SurfaceProducts
from hhemt.surface.record import MissingAudit, SurfaceRecord

CAUSES = ("inside_source", "between_sources", "outside_sources")


def write_tif(path, values, transform):
    values = np.asarray(values, dtype="float64")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype="float64",
        crs="EPSG:26918",
        transform=transform,
        nodata=-9999,
    ) as raster:
        raster.write(values, 1)
    return path


def source(path, name, *, vertical_epsg=5703, **changes):
    return SurfaceSource(name=name, path=path, horizontal_epsg=26918, vertical_epsg=vertical_epsg, **changes)


def system(tmp_path, sources, method="refuse", system_vertical=5703):
    stanza = SurfacePreparation(
        sources=sources,
        missing_values={cause: {"method": method} for cause in CAUSES},
        outside_watershed={"treatment": "open"},
    )
    return SimpleNamespace(
        system_directory=tmp_path,
        crs=SimpleNamespace(horizontal_epsg=26918, vertical_epsg=system_vertical),
        target_dem_resolution=1,
        processed_xllcorner=None,
        processed_yllcorner=None,
        nrows=None,
        ncols=None,
        surface_preparation=stanza,
    )


def analysis(*keys):
    return SimpleNamespace(adapter_keys=list(keys))


def preflight(cfg_system, cfg_analysis):
    result = validation.ValidationResult(context="preflight")
    validation._validate_surface_preparation_reads(cfg_system, cfg_analysis, result)
    return result


def errors_of(result, field_part):
    return [issue for issue in result.errors if field_part in issue.field]


@pytest.fixture
def fine_and_coarse(tmp_path):
    fine = write_tif(tmp_path / "fine.tif", np.ones((4, 4)), from_origin(0, 4, 1, 1))
    coarse = write_tif(tmp_path / "coarse.tif", np.full((2, 2), 5.0), from_origin(0, 4, 2, 2))
    return fine, coarse


def test_mask_is_refused_for_triton_and_admitted_for_an_adapter_that_realizes_it(tmp_path, monkeypatch):
    fine = write_tif(tmp_path / "fine.tif", np.ones((2, 2)), from_origin(0, 2, 1, 1))
    cfg = system(tmp_path, [source(fine, "fine")], method="mask")

    refused = preflight(cfg, analysis("triton"))
    assert [issue.field for issue in refused.errors] == ["system.surface_preparation.missing_values"]
    assert "triton" in refused.errors[0].message

    capable = replace(registry.descriptor("triton"), key="capable", realizes_masked_cells=True)
    monkeypatch.setattr(validation, "_licensed_adapter_descriptors", lambda cfg_analysis: iter([("capable", capable)]))
    assert preflight(cfg, analysis("capable")).errors == []


def test_mask_is_not_judged_against_an_adapter_that_reads_no_surface_products(tmp_path):
    fine = write_tif(tmp_path / "fine.tif", np.ones((2, 2)), from_origin(0, 2, 1, 1))
    cfg = system(tmp_path, [source(fine, "fine")], method="mask")
    assert preflight(cfg, analysis("swmm")).errors == []


def test_a_non_finest_source_without_resampling_is_refused(tmp_path, fine_and_coarse):
    fine, coarse = fine_and_coarse
    cfg = system(tmp_path, [source(fine, "fine"), source(coarse, "coarse")])
    result = preflight(cfg, analysis("swmm"))
    assert [issue.field for issue in result.errors] == ["system.surface_preparation.sources[1].resampling"]
    assert "coarse" in result.errors[0].message


def test_the_finest_source_with_a_resampling_is_refused(tmp_path, fine_and_coarse):
    fine, coarse = fine_and_coarse
    cfg = system(
        tmp_path,
        [source(coarse, "coarse", resampling="nearest"), source(fine, "fine", resampling="bilinear")],
    )
    result = preflight(cfg, analysis("swmm"))
    assert [issue.field for issue in result.errors] == ["system.surface_preparation.sources[1].resampling"]
    assert "fine" in result.errors[0].message


def test_finest_is_the_first_of_equal_cells(tmp_path):
    first = write_tif(tmp_path / "first.tif", np.ones((2, 2)), from_origin(0, 2, 1, 1))
    second = write_tif(tmp_path / "second.tif", np.ones((2, 2)), from_origin(4, 2, 1, 1))
    cfg = system(tmp_path, [source(first, "first"), source(second, "second", resampling="nearest")])
    assert preflight(cfg, analysis("swmm")).errors == []


def test_a_correct_declaration_passes_and_prints_the_audit_without_writing_products(tmp_path, fine_and_coarse, capsys):
    fine, coarse = fine_and_coarse
    cfg = system(tmp_path, [source(fine, "fine"), source(coarse, "coarse", resampling="average")])
    assert preflight(cfg, analysis("swmm")).errors == []
    printed = capsys.readouterr().out
    for cause in CAUSES:
        assert f"[Surface missing] {cause}: cells=0" in printed
    products = SurfaceProducts.for_system(cfg)
    assert not products.merged_native.exists()
    assert not products.supplying_source.exists()
    assert not products.record.exists()


def test_the_audit_counts_each_cause_from_an_in_memory_merge(tmp_path, capsys):
    values = np.ones((2, 2))
    values[0, 1] = -9999
    path = write_tif(tmp_path / "gap.tif", values, from_origin(0, 2, 1, 1))
    cfg = system(tmp_path, [source(path, "gap")])
    # The declaration is sound, so the audit prints; refusing the missing cell belongs to the runner.
    assert preflight(cfg, analysis("swmm")).errors == []
    printed = capsys.readouterr().out
    assert "[Surface missing] inside_source: cells=1, area_m2=1" in printed
    assert "[Surface missing] between_sources: cells=0" in printed
    assert "[Surface missing] outside_sources: cells=0" in printed


def test_the_audit_is_read_from_the_record_when_setup_has_published_it(tmp_path, fine_and_coarse, monkeypatch, capsys):
    fine, coarse = fine_and_coarse
    cfg = system(tmp_path, [source(fine, "fine"), source(coarse, "coarse", resampling="average")])
    products = SurfaceProducts.for_system(cfg)
    record = SurfaceRecord()
    record.missing_value_audit = {
        cause: MissingAudit(cell_count=7 + index, area_m2=7.0 + index, largest_connected_area_m2=3.0)
        for index, cause in enumerate(CAUSES)
    }
    products.record.parent.mkdir(parents=True)
    record.write(products.record)

    def forbidden(*args, **kwargs):
        raise AssertionError("a published audit must not be rebuilt by a merge")

    monkeypatch.setattr(merge_module, "merge_sources", forbidden)
    assert preflight(cfg, analysis("swmm")).errors == []
    printed = capsys.readouterr().out
    assert "[Surface missing] inside_source: cells=7" in printed
    assert "[Surface missing] outside_sources: cells=9" in printed


def unavailable_group():
    return SimpleNamespace(
        best_available=False,
        transformers=[],
        unavailable_operations=[
            SimpleNamespace(grids=[SimpleNamespace(short_name="missing-geoid.tif", available=False)])
        ],
    )


def test_an_unavailable_vertical_transformation_is_reported_beside_the_other_errors(
    tmp_path, fine_and_coarse, monkeypatch, capsys
):
    fine, coarse = fine_and_coarse
    monkeypatch.setattr(pyproj.transformer, "TransformerGroup", lambda *args, **kwargs: unavailable_group())
    cfg = system(
        tmp_path,
        [source(fine, "fine", vertical_epsg=5703), source(coarse, "coarse")],
        system_vertical=5773,
    )
    result = preflight(cfg, analysis("swmm"))
    assert sorted(issue.field for issue in result.errors) == [
        "system.surface_preparation.sources[0].vertical_epsg",
        "system.surface_preparation.sources[1].resampling",
        "system.surface_preparation.sources[1].vertical_epsg",
    ]
    vertical = errors_of(result, "sources[0].vertical_epsg")[0]
    assert "fine" in vertical.message and "5703" in vertical.message and "5773" in vertical.message
    assert "missing-geoid.tif" in vertical.message
    assert "[Surface missing]" not in capsys.readouterr().out, "the audit waits until nothing else is refused"


def test_an_explicit_offset_admits_the_unavailable_transformation(tmp_path, monkeypatch):
    fine = write_tif(tmp_path / "fine.tif", np.ones((2, 2)), from_origin(0, 2, 1, 1))
    monkeypatch.setattr(pyproj.transformer, "TransformerGroup", lambda *args, **kwargs: unavailable_group())
    cfg = system(tmp_path, [source(fine, "fine", vertical_offset_m=0.25)], system_vertical=5773)
    assert errors_of(preflight(cfg, analysis("swmm")), "vertical_epsg") == []


def test_a_descriptor_source_is_judged_by_the_checks_that_need_no_file(tmp_path):
    entry = SurfaceSource(name="survey", descriptor="us_3dep_1m", vertical_epsg=5703)
    cfg = system(tmp_path, [entry], method="mask")
    result = preflight(cfg, analysis("triton"))
    assert [issue.field for issue in result.errors] == ["system.surface_preparation.missing_values"]


def test_a_config_with_no_stanza_is_not_judged():
    assert preflight(SimpleNamespace(), analysis("triton")).errors == []


def test_realizes_masked_cells_is_a_bool_defaulting_false_and_false_for_the_triton_family():
    descriptor = base.Descriptor(
        key="x", label="X", launch_capabilities=base.LaunchCapabilities(frozenset({base.ParallelForm.SERIAL}))
    )
    assert descriptor.realizes_masked_cells is False
    assert replace(descriptor, realizes_masked_cells=True).realizes_masked_cells is True
    with pytest.raises(ValueError, match="realizes_masked_cells"):
        replace(descriptor, realizes_masked_cells="yes")
    assert registry.descriptor("triton").realizes_masked_cells is False
    assert registry.descriptor("tritonswmm").realizes_masked_cells is False
