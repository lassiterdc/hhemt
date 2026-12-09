"""AC-F1-1 and DR-10: the data-year check over the year-tracked surface inputs, in preparation and in preflight."""

from __future__ import annotations

import geopandas as gpd
import pytest
from rasterio.transform import from_origin
from shapely.geometry import box

from hhemt.exceptions import ConfigurationError
from hhemt.surface.config import SurfacePreparation
from hhemt.surface.locator import SurfaceProducts
from hhemt.surface.record import SurfaceRecord
from hhemt.surface.runner import checksum, input_record, prepare_surface_from
from hhemt.surface.years import check_data_years
from hhemt.validation import ValidationResult, _validate_data_years
from tests.test_surface_runner import config as runner_config
from tests.test_surface_runner import write_raster

INTERVALS = ["2019/2019", "2021/2021"]


def _stanza(**extra):
    return SurfacePreparation(
        sources=[{"name": "dem", "path": "dem.tif", "horizontal_epsg": 3857, "vertical_epsg": 5703}],
        missing_values={
            "inside_source": {"method": "refuse"},
            "between_sources": {"method": "refuse"},
            "outside_sources": {"method": "refuse"},
        },
        outside_watershed={"treatment": "open"},
        **extra,
    )


def _file(tmp_path, name):
    path = tmp_path / name
    path.write_text(name)
    return path


def _rows(tmp_path, *, lookup_year=None):
    """Elevation 2019 (read), land cover 2021 (supplied), footprints unknown, and a lookup with the given year."""
    return [
        input_record("dem", _file(tmp_path, "dem"), "elevation", data_year="2019/2019", data_year_origin="read"),
        input_record("landuse", _file(tmp_path, "landuse"), "land_cover", data_year="2021/2021"),
        input_record("footprints", _file(tmp_path, "buildings"), "footprints", data_year="unknown"),
        input_record("lookup", _file(tmp_path, "lookup"), "lookup", data_year=lookup_year),
    ]


def test_the_data_year_check_decides_a_mix_of_intervals_by_the_exact_acknowledged_set(tmp_path, capsys):
    with pytest.raises(ConfigurationError) as absent:
        check_data_years(_rows(tmp_path), _stanza())
    assert "lookup (" in str(absent.value) and "landuse (" not in str(absent.value)

    rows = _rows(tmp_path, lookup_year="2021/2021")
    with pytest.raises(ConfigurationError) as mixed:
        check_data_years(rows, _stanza())
    text = str(mixed.value)
    for fragment in ("dem (", "2019/2019", "read", "landuse (", "2021/2021", "supplied", "acknowledged_data"):
        assert fragment in text
    assert "- 2019/2019" in text and "- 2021/2021" in text
    assert "footprints" not in text

    capsys.readouterr()
    decision = check_data_years(rows, _stanza(acknowledged_data_year_intervals=INTERVALS))
    warning = capsys.readouterr().out
    assert "footprints" in warning and "unknown" in warning
    assert (decision.observed, decision.acknowledged, decision.unknown) == (INTERVALS, INTERVALS, ["footprints"])

    with pytest.raises(ConfigurationError) as differing:
        check_data_years(rows, _stanza(acknowledged_data_year_intervals=["2019/2019", "2020/2020"]))
    assert "2020/2020" in str(differing.value) and "2021/2021" in str(differing.value)


def test_rows_outside_the_year_tracked_roles_are_not_read(tmp_path):
    rows = [
        *_rows(tmp_path, lookup_year="2019/2019")[:1],
        input_record("bc", _file(tmp_path, "bc"), "bc_series", data_year="1990/1990"),
        input_record("seed", _file(tmp_path, "seed"), "initial_condition"),
    ]
    assert check_data_years(rows, _stanza()).observed == ["2019/2019"]


def test_a_year_given_as_dates_is_compared_by_its_calendar_years(tmp_path):
    rows = [
        input_record("dem", _file(tmp_path, "dem"), "elevation", data_year="2019-03-01/2019-11-30"),
        input_record("landuse", _file(tmp_path, "landuse"), "land_cover", data_year="2019"),
    ]
    assert check_data_years(rows, _stanza()).observed == ["2019/2019"]


def _cfg(tmp_path, *, dem_year="2019/2019", footprint_year="2021/2021", acknowledged=()):
    """A 4x2 native DEM (two target cells) with a footprints file, each with the stated data year."""
    cfg = runner_config(tmp_path, [[1, 3, 5, 7], [1, 3, 5, 7]], cols=2, rows=1)
    stanza = cfg.surface_preparation.model_dump(mode="json")
    stanza["sources"][0]["data_year"] = dem_year
    gpd.GeoDataFrame(geometry=[box(0, 1, 2, 2)], crs="EPSG:3857").to_file(tmp_path / "buildings.gpkg")
    stanza["footprints"] = {"path": str(tmp_path / "buildings.gpkg"), "data_year": footprint_year}
    stanza["acknowledged_data_year_intervals"] = list(acknowledged)
    cfg.surface_preparation = SurfacePreparation.model_validate(stanza)
    return cfg


def _prepare(cfg, *, overwrite):
    products = SurfaceProducts.for_system(cfg)
    return products, prepare_surface_from(cfg.surface_preparation, cfg, products, overwrite=overwrite)


def _restate(cfg, **changes):
    stanza = cfg.surface_preparation.model_dump(mode="json")
    for key, value in changes.items():
        if key == "dem_year":
            stanza["sources"][0]["data_year"] = value
        elif key == "footprint_year":
            stanza["footprints"]["data_year"] = value
        else:
            stanza[key] = value
    cfg.surface_preparation = SurfacePreparation.model_validate(stanza)


def test_a_refused_mix_publishes_no_product_with_or_without_overwrite(tmp_path):
    cfg = _cfg(tmp_path)
    products = SurfaceProducts.for_system(cfg)
    for overwrite in (True, False):
        with pytest.raises(ConfigurationError, match="acknowledged_data_year_intervals"):
            prepare_surface_from(cfg.surface_preparation, cfg, products, overwrite=overwrite)
        assert not products.record.exists()
        assert not products.dem.exists()


def test_a_cached_surface_is_refused_again_against_a_record_that_predates_the_check(tmp_path):
    cfg = _cfg(tmp_path, acknowledged=INTERVALS)
    products, record = _prepare(cfg, overwrite=True)
    assert record.data_years.observed == INTERVALS
    record.model_copy(update={"data_years": None}).write(products.record)
    dem_sha = checksum(products.dem)

    _restate(cfg, acknowledged_data_year_intervals=[])
    with pytest.raises(ConfigurationError, match="acknowledged_data_year_intervals"):
        prepare_surface_from(cfg.surface_preparation, cfg, products, overwrite=False)
    assert SurfaceRecord.read(products.record).data_years is None
    assert checksum(products.dem) == dem_sha

    _restate(cfg, acknowledged_data_year_intervals=INTERVALS)
    again = prepare_surface_from(cfg.surface_preparation, cfg, products, overwrite=False)
    assert again.data_years.acknowledged == INTERVALS
    assert SurfaceRecord.read(products.record).data_years.acknowledged == INTERVALS


def test_an_acknowledgement_only_change_is_re_decided_without_rewriting_the_dem(tmp_path):
    cfg = _cfg(tmp_path, acknowledged=INTERVALS)
    products, _ = _prepare(cfg, overwrite=True)
    before = (checksum(products.dem), products.dem.stat().st_mtime_ns)

    _restate(cfg, acknowledged_data_year_intervals=["2021/2021", "2019/2019"])
    _, record = _prepare(cfg, overwrite=False)
    assert record.data_years.acknowledged == ["2021/2021", "2019/2019"]
    assert (checksum(products.dem), products.dem.stat().st_mtime_ns) == before


def test_a_changed_data_year_on_unchanged_inputs_is_re_decided_without_a_rebuild(tmp_path):
    cfg = _cfg(tmp_path, footprint_year="unknown")
    products, first = _prepare(cfg, overwrite=True)
    assert first.data_years.unknown == ["footprints"] and first.data_years.observed == ["2019/2019"]
    before = products.dem.stat().st_mtime_ns

    _restate(cfg, footprint_year="2019/2019")
    _, second = _prepare(cfg, overwrite=False)
    assert second.data_years.unknown == []
    assert second.data_years.observed == ["2019/2019"]
    assert products.dem.stat().st_mtime_ns == before


def test_a_source_changed_at_the_same_path_is_rebuilt_and_paired_with_its_own_year(tmp_path):
    cfg = _cfg(tmp_path, dem_year="2019/2019", footprint_year="2019/2019")
    products, first = _prepare(cfg, overwrite=True)
    sha_a = checksum(products.dem)
    row_a = next(row for row in first.data_years.inputs if row.name == "dem")

    write_raster(tmp_path / "dem.tif", [[2, 4, 6, 8], [2, 4, 6, 8]], from_origin(0, 2, 1, 1))
    _restate(cfg, dem_year="2021/2021")
    with pytest.raises(ConfigurationError, match="acknowledged_data_year_intervals"):
        _prepare(cfg, overwrite=False)
    assert checksum(products.dem) == sha_a

    _restate(cfg, acknowledged_data_year_intervals=INTERVALS)
    _, second = _prepare(cfg, overwrite=False)
    row_b = next(row for row in second.data_years.inputs if row.name == "dem")
    assert row_b.sha256 != row_a.sha256 and row_b.data_year == "2021/2021"
    assert checksum(products.dem) != sha_a


def test_preflight_runs_the_same_check_over_the_same_rows(tmp_path):
    cfg = _cfg(tmp_path)
    result = ValidationResult()
    _validate_data_years(cfg, result)
    assert [issue.field for issue in result.errors] == ["system.surface_preparation.acknowledged_data_year_intervals"]
    assert "2019/2019" in result.errors[0].message and "2021/2021" in result.errors[0].message

    _restate(cfg, acknowledged_data_year_intervals=INTERVALS)
    acknowledged = ValidationResult()
    _validate_data_years(cfg, acknowledged)
    assert acknowledged.is_valid
