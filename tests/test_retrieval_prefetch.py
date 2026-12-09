"""DR-11 prefetch: a descriptor-keyed source is fetched at run entry, filled from its descriptor and verified at setup.

The descriptors here are registered test doubles whose fetch callables write native-header GeoTIFFs, so the real
fetcher, manifest, checksum and fill code run without a network.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from shapely.geometry import box

from hhemt import validation
from hhemt.analysis import TRITONSWMM_analysis
from hhemt.exceptions import ConfigurationError
from hhemt.retrieval import registry
from hhemt.retrieval.base import SourceDescriptor
from hhemt.surface.config import InputReference, SurfacePreparation, SurfaceSource
from hhemt.surface.ingest import fill_from_descriptor, load_source, prefetch_surface_inputs
from hhemt.surface.locator import SurfaceProducts

CAUSES = ("inside_source", "between_sources", "outside_sources")
WORLD = "POLYGON((-180 -90, 180 -90, 180 90, -180 90, -180 -90))"
WATERSHED = (380000.0, 4070000.0, 381000.0, 4071000.0)
SWMM_ONLY = SimpleNamespace(adapter_keys=["swmm"])


class Recorder:
    """A fetch callable that records its requests and writes one 26918 tile per call."""

    def __init__(self):
        self.calls = []

    def __call__(self, bbox, dest, options):
        self.calls.append((bbox, dict(options)))
        path = dest / "tile.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=4,
            width=4,
            count=1,
            dtype="float64",
            crs="EPSG:26918",
            transform=from_origin(380000, 4071000, 250, 250),
            nodata=-9999,
        ) as raster:
            raster.write(np.full((4, 4), 7.0), 1)
        return [path]


def make_descriptor(key, fetch, *, vertical_epsg=5703):
    return SourceDescriptor(
        key=key,
        label=key,
        layer="elevation",
        coverage=WORLD,
        horizontal_epsg="per_file",
        vertical_epsg=vertical_epsg,
        native_cell_size=250.0,
        data_year="2013/2014",
        license_statements=({"text": "public domain", "url": "https://example.org/terms", "read_date": "2026-12-01"},),
        license_applied="CC0-1.0",
        license_reason=None,
        fetch=fetch,
    )


@pytest.fixture
def recorder(monkeypatch):
    fetch = Recorder()
    for key, vertical in (("test_dem", 5703), ("test_dem_no_vertical", None), ("test_footprints", 5703)):
        monkeypatch.setitem(registry._DESCRIPTORS, key, make_descriptor(key, fetch, vertical_epsg=vertical))
    return fetch


def system(tmp_path, entries, *, anchors=None, buffer_m=100.0):
    watershed = tmp_path / "watershed.gpkg"
    gpd.GeoDataFrame(geometry=[box(*WATERSHED)], crs=26918).to_file(watershed)
    x, y, rows, cols = anchors or (None, None, None, None)
    stanza = SurfacePreparation(
        sources=entries,
        missing_values={cause: {"method": "refuse"} for cause in CAUSES},
        outside_watershed={"treatment": "open"},
        fetch_buffer_m=buffer_m,
    )
    return SimpleNamespace(
        system_directory=tmp_path,
        watershed_gis_polygon=watershed,
        crs=SimpleNamespace(horizontal_epsg=26918, vertical_epsg=5703),
        target_dem_resolution=250,
        processed_xllcorner=x,
        processed_yllcorner=y,
        nrows=rows,
        ncols=cols,
        surface_preparation=stanza,
    )


def entry(**changes):
    return SurfaceSource(name="dem", descriptor="test_dem", **changes)


def cache(cfg_system, key="test_dem"):
    # Source downloads are shared across target resolutions; only the prepared products have a per-resolution directory.
    return Path(cfg_system.system_directory) / "surface" / "retrieved" / key


def preflight_reads(cfg_system):
    result = validation.ValidationResult(context="preflight")
    validation._validate_surface_preparation_reads(cfg_system, SWMM_ONLY, result)
    return result


def to_4326(west, south, east, north):
    return Transformer.from_crs(26918, 4326, always_xy=True).transform_bounds(west, south, east, north)


def test_a_cold_cache_fetches_the_watershed_bounds_grown_by_the_buffer_and_derives_the_grid_from_the_file(
    tmp_path, recorder
):
    """Property: with no anchors and an empty cache, the fetch box is the buffered watershed bounds, in EPSG:4326.

    Class: one descriptor-only elevation source, empty cache, no anchors. Why: the fetch area is fixed before any
    source exists, so the prepared grid can only come from the fetched file afterwards. What kills it: waiting on a
    grid, fetching the unbuffered bounds or the whole coverage. Second correct implementation: buffering after
    reprojection to 4326; the assertions compare against the box buffered in the system CRS.
    """
    cfg = system(tmp_path, [entry()], buffer_m=100.0)
    manifests = prefetch_surface_inputs(cfg)

    west, south, east, north = WATERSHED
    bbox, _options = recorder.calls[0]
    assert bbox == pytest.approx(to_4326(west - 100, south - 100, east + 100, north + 100), abs=1e-9)
    assert manifests == [cache(cfg) / "manifest.json"]
    manifest = json.loads(manifests[0].read_text())
    assert manifest["descriptor_key"] == "test_dem"
    assert manifest["files"]["tile.tif"]["horizontal_epsg"] == 26918

    crs, transform, (rows, cols) = SurfaceProducts.for_system(cfg).prepared_grid([cache(cfg) / "tile.tif"])
    assert crs.to_epsg() == 26918 and (rows, cols) == (4, 4) and transform.c == 380000


def test_a_warm_cache_is_kept_and_a_changed_option_refetches(tmp_path, recorder):
    """Property: a checksum-verified cache for the same options over a covering box is not fetched again.

    Class: the same stanza twice, then an option changed. Why: a 1 m LiDAR download per run is unaffordable, yet a
    cache fetched for other options is another product. What kills it: always refetching, or reusing across
    options. Second correct implementation: recording the options in the manifest; the assertions count calls.
    """
    cfg = system(tmp_path, [entry()])
    prefetch_surface_inputs(cfg)
    prefetch_surface_inputs(cfg)
    assert len(recorder.calls) == 1
    cfg.surface_preparation.sources[0] = entry(descriptor_options={"project": "other"})
    prefetch_surface_inputs(cfg)
    assert len(recorder.calls) == 2


def test_anchors_fix_the_fetch_area_to_the_prepared_grid_extent(tmp_path, recorder):
    """Property: with the four anchors set the fetch box is the prepared grid's extent, with no buffer.

    Class: anchors for a 4 by 4 grid of 250 m cells, a buffer absent. Why: the grid is known before any source
    exists. What kills it: still using the watershed bounds. Second correct implementation: computing the extent
    from the transform by hand; the assertion compares the box.
    """
    cfg = system(tmp_path, [entry()], anchors=(380000.0, 4070000.0, 4, 4), buffer_m=None)
    prefetch_surface_inputs(cfg)
    assert recorder.calls[0][0] == pytest.approx(to_4326(*WATERSHED), abs=1e-9)


def test_an_entry_value_wins_and_an_omitted_one_is_filled_with_origin_read(tmp_path, recorder):
    """Property: the descriptor fills only what the entry omits, and a per_file descriptor fills no horizontal_epsg.

    Class: an entry stating vertical_epsg 5773 against one stating nothing. Why: DR-11's fill rule. What kills it:
    the descriptor overwriting the entry, or filling the literal per_file. Second correct implementation: filling
    at load; the assertions read the filled entry and its origins.
    """
    own = fill_from_descriptor(entry(vertical_epsg=5773))
    assert own.vertical_epsg == 5773 and own.origins == {"data_year": "read"}
    filled = fill_from_descriptor(entry())
    assert filled.vertical_epsg == 5703 and filled.data_year == "2013/2014"
    assert filled.horizontal_epsg is None
    assert filled.origins == {"vertical_epsg": "read", "data_year": "read"}
    assert fill_from_descriptor(entry(data_year="2020")).origins == {"vertical_epsg": "read"}
    path_entry = SurfaceSource(name="p", path="a.tif", horizontal_epsg=26918, vertical_epsg=5703)
    assert fill_from_descriptor(path_entry) is path_entry


def test_prefetch_fills_the_stanza_in_place_for_the_run(tmp_path, recorder):
    """Property: after prefetch the system's own stanza holds the filled entries, so later run-entry steps read them.

    Class: an unfilled entry before and after. Why: the PROJ-grid prefetch beside it reads each entry's vertical
    CRS. What kills it: filling a copy. Second correct implementation: the grid prefetch filling its own copy.
    """
    cfg = system(tmp_path, [entry()])
    assert cfg.surface_preparation.sources[0].vertical_epsg is None
    prefetch_surface_inputs(cfg)
    assert cfg.surface_preparation.sources[0].vertical_epsg == 5703


def test_setup_refuses_a_deleted_manifest_and_an_altered_file_and_never_fetches(tmp_path, recorder):
    """Property: the setup rule refuses a descriptor-keyed source whose manifest is absent or whose file differs.

    Class: an intact cache, the same cache with a byte appended to the tile, and with the manifest deleted. Why:
    setup runs where the network may be off, so it only verifies. What kills it: fetching at setup, or loading an
    unverified file. Second correct implementation: verifying in the setup runner; the assertions read the error.
    """
    cfg = system(tmp_path, [entry()])
    prefetch_surface_inputs(cfg)
    declared = cfg.surface_preparation.sources[0]
    tile = cache(cfg) / "tile.tif"
    pristine = tile.read_bytes()
    assert load_source(declared, cfg).files[0].array.shape == (4, 4)

    tile.write_bytes(pristine + b"\0")
    with pytest.raises(ConfigurationError, match="checksum differs"):
        load_source(declared, cfg)
    tile.write_bytes(pristine)
    (cache(cfg) / "manifest.json").unlink()
    with pytest.raises(ConfigurationError, match="manifest is absent"):
        load_source(declared, cfg)
    assert len(recorder.calls) == 1


def test_setup_fills_an_unfilled_entry_from_the_descriptor(tmp_path, recorder):
    """Property: load_source fills the entry itself, so a setup process that never ran prefetch still ingests.

    Class: the stanza's original unfilled entry loaded after a prefetch of another stanza copy. Why: setup runs in
    a separate process from the submitting one. What kills it: requiring prefetch's in-memory fill.
    """
    prefetch_surface_inputs(system(tmp_path, [entry()]))
    loaded = load_source(entry(), system(tmp_path, [entry()]))
    assert loaded.entry.vertical_epsg == 5703 and loaded.entry.origins["vertical_epsg"] == "read"


def test_a_descriptor_entry_with_no_vertical_after_the_fill_is_refused_by_preflight_and_prefetch(tmp_path, recorder):
    """Property: DR-3's refusal of a descriptor entry whose vertical_epsg is still unset after the fill.

    Class: a descriptor with no vertical CRS and an entry stating none, against the same entry stating one. Why:
    nothing downstream can reconcile heights without it. What kills it: skipping the unfilled entry in preflight,
    or letting prefetch hand it on. Second correct implementation: refusing at ingest; the assertions read the
    preflight issue's field and the prefetch error.
    """
    bare = SurfaceSource(name="dem", descriptor="test_dem_no_vertical")
    cfg = system(tmp_path, [bare])
    result = preflight_reads(cfg)
    assert [issue.field for issue in result.errors] == ["system.surface_preparation.sources[0].vertical_epsg"]
    with pytest.raises(ConfigurationError, match="supplies no vertical_epsg"):
        prefetch_surface_inputs(cfg)

    stated = system(tmp_path, [bare.model_copy(update={"vertical_epsg": 5703})])
    assert preflight_reads(stated).errors == []


def test_preflight_names_an_unregistered_descriptor(tmp_path, recorder):
    """Property: a descriptor the fill cannot resolve is a preflight issue naming the descriptor field.

    Class: an unregistered key. Why: the fill is where the descriptor is read. What kills it: letting the
    ConfigurationError escape the accumulating preflight.
    """
    cfg = system(tmp_path, [SurfaceSource(name="dem", descriptor="not_registered")])
    assert [issue.field for issue in preflight_reads(cfg).errors] == [
        "system.surface_preparation.sources[0].descriptor"
    ]


@pytest.mark.parametrize(
    ("anchors", "descriptor", "buffer_m", "refused"),
    [
        (None, True, None, True),
        (None, True, 50.0, False),
        ((380000.0, 4070000.0, 4, 4), True, 50.0, True),
        ((380000.0, 4070000.0, 4, 4), True, None, False),
        (None, False, 50.0, True),
        (None, False, None, False),
    ],
)
def test_fetch_buffer_is_required_with_a_descriptor_and_no_anchors_and_refused_otherwise(
    tmp_path, recorder, anchors, descriptor, buffer_m, refused
):
    """Property: fetch_buffer_m is present exactly when a descriptor is named and the four anchors are unset.

    Class: the six combinations of anchors, descriptor and buffer. Why: the buffer is read only in that case, so
    elsewhere a stated value is a silent no-op. What kills it: judging only the missing case.
    """
    if descriptor:
        source = entry(vertical_epsg=5703)
    else:
        source = SurfaceSource(name="dem", path=tmp_path / "a.tif", horizontal_epsg=26918, vertical_epsg=5703)
    cfg = system(tmp_path, [source], anchors=anchors, buffer_m=buffer_m)
    result = validation.ValidationResult(context="preflight")
    validation._validate_fetch_buffer(cfg, result)
    assert [issue.field for issue in result.errors] == (
        ["system.surface_preparation.fetch_buffer_m"] if refused else []
    )


def test_a_footprints_descriptor_is_fetched_with_the_sources(tmp_path, recorder):
    """Property: the footprints descriptor is fetched into its own cache beside the sources.

    Class: one elevation source and a footprints reference by descriptor. Why: DR-11 prefetches both. What kills
    it: fetching sources only. Second correct implementation: a second call; the assertions read both manifests.
    """
    cfg = system(tmp_path, [entry()])
    cfg.surface_preparation.footprints = InputReference(descriptor="test_footprints")
    manifests = prefetch_surface_inputs(cfg)
    assert manifests == [cache(cfg) / "manifest.json", cache(cfg, "test_footprints") / "manifest.json"]
    assert all(path.is_file() for path in manifests)


def test_run_entry_prefetches_each_system_before_any_other_entry_check(tmp_path, recorder):
    """Property: Analysis.run fetches the descriptor sources of the system it runs before the next entry check.

    Class: a stand-in analysis whose first later check raises a sentinel. Why: the fetch must happen in the
    submitting process before the workflow is written. What kills it: no call, or a call after the checks.
    Second correct implementation: prefetching inside submit_workflow; the assertions read the cache.
    """

    class Stop(Exception):
        pass

    def stop():
        raise Stop

    cfg = system(tmp_path, [entry()])
    standin = SimpleNamespace(
        cfg_analysis=SimpleNamespace(toggle_sensitivity_analysis=False),
        _system=SimpleNamespace(cfg_system=cfg),
        _refuse_unlicensed_adapters=lambda: None,
        _refuse_undefined_inflow_nodes=stop,
    )
    with pytest.raises(Stop):
        TRITONSWMM_analysis.run(standin)
    assert (cache(cfg) / "manifest.json").is_file()
    assert cfg.surface_preparation.sources[0].vertical_epsg == 5703


def test_the_record_states_which_reference_fields_a_descriptor_filled(tmp_path, recorder):
    """Property: an ingest input row records a descriptor-filled field with origin read and an entry's own as supplied.

    Class: an entry stating nothing against one stating vertical_epsg 5703 (the system's own, so no grid is
    needed), both loaded from one cache. Why: the record is the provenance of every reference, so a filled
    value must not read as the study's own. What kills it: inferring a non-null data_year as supplied, or
    recording no origin for the EPSG codes. Second correct
    implementation: a separate origins table in the record; the assertions read the input rows and their
    round trip through record.json.
    """
    from hhemt.surface.record import SurfaceRecord
    from hhemt.surface.runner import _file_inputs, record_stage

    cfg = system(tmp_path, [entry()])
    prefetch_surface_inputs(cfg)
    filled_row = _file_inputs(load_source(entry(), cfg), "elevation")[0]
    assert (filled_row.data_year_origin, filled_row.vertical_epsg_origin) == ("read", "read")
    assert filled_row.horizontal_epsg is None and filled_row.horizontal_epsg_origin is None

    own_row = _file_inputs(load_source(entry(vertical_epsg=5703, data_year="2020"), cfg), "elevation")[0]
    assert (own_row.data_year_origin, own_row.vertical_epsg_origin) == ("supplied", "supplied")

    products = SurfaceProducts.for_system(cfg)
    record_stage(products, "ingest", inputs=[filled_row, own_row], operations=[], outputs={})
    rows = SurfaceRecord.read(products.record).stages[0].inputs
    assert [(row.vertical_epsg_origin, row.data_year_origin) for row in rows] == [
        ("read", "read"),
        ("supplied", "supplied"),
    ]
