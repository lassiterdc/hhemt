"""One prepared-product directory and one set of ASCII file names per distinct target resolution.

A system directory can be prepared for more than one ``target_dem_resolution`` (sensitivity members differ in it), so
a finished-looking product written from one resolution's grid must never be found by another. The locator root, the
three ASCII file names the system writes and the EDA reader's DEM name all spell the resolution through
``resolution_token``; every cent-exact resolution keeps the name it has always had.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
import rasterio
import yaml
from rasterio.transform import from_origin

from hhemt.exceptions import ProcessingError
from hhemt.plot_system import TRITONSWMM_system_plotting
from hhemt.surface.locator import SurfaceProducts, resolution_token
from hhemt.surface.runner import prepare_surface_from
from tests.test_sensitivity_system_target_reads_config import _system_cfg_dict
from tests.test_surface_runner import config as surface_config


@pytest.mark.parametrize(
    "resolution,token",
    [
        (10.0, "10.00"),
        (10, "10.00"),
        (0.5, "0.50"),
        (3.5, "3.50"),
        (2.67, "2.67"),
        (10.001, "10.001"),
        (2.675, "2.675"),
    ],
)
def test_a_cent_exact_resolution_keeps_its_two_decimal_name_and_any_other_is_spelled_exactly(resolution, token):
    assert resolution_token(resolution) == token


@pytest.mark.parametrize("a,b", [(10.001, 10.004), (2.675, 2.67), (10.0, 10.001), (1e-05, 0.0)])
def test_close_resolutions_never_share_a_token(a, b):
    """The ``:.2f`` spelling gave 10.001 and 10.004 one name, and 2.675 and 2.67 one name."""
    assert resolution_token(a) != resolution_token(b)


def test_no_token_is_shared_across_a_dense_run_of_resolutions():
    values = {round(0.001 * n, 3) for n in range(1, 40000)}
    tokens = {resolution_token(value) for value in values}
    assert len(tokens) == len(values)


def _products(system_directory: Path, resolution: float) -> SurfaceProducts:
    return SurfaceProducts.for_system(
        SimpleNamespace(system_directory=system_directory, target_dem_resolution=resolution)
    )


def test_the_locator_gives_each_resolution_its_own_product_directory_and_shares_none_of_its_files(tmp_path):
    first, second = _products(tmp_path, 10.001), _products(tmp_path, 10.004)
    assert first.dem.parent != second.dem.parent
    assert first.dem.parent == tmp_path / "surface" / "10.001m"
    paths = {name: (getattr(first, name), getattr(second, name)) for name in ("merged_native", "dem", "record")}
    assert all(one != other for one, other in paths.values())
    assert _products(tmp_path, 10.0).dem == tmp_path / "surface" / "10.00m" / "dem.tif"


def test_preparing_a_second_resolution_builds_its_own_products_and_leaves_the_first_untouched(tmp_path):
    """A fresh setup per resolution, then an explicit rebuild of one, over one shared system directory."""
    fine = surface_config(tmp_path, [[1, 3, 5, 7], [1, 3, 5, 7]], target=1, cols=4, rows=2)
    coarse = surface_config(tmp_path, [[1, 3, 5, 7], [1, 3, 5, 7]], target=2, cols=2, rows=1)
    fine_products, coarse_products = SurfaceProducts.for_system(fine), SurfaceProducts.for_system(coarse)

    prepare_surface_from(fine.surface_preparation, fine, fine_products, overwrite=False)
    fine_bytes = fine_products.dem.read_bytes()
    prepare_surface_from(coarse.surface_preparation, coarse, coarse_products, overwrite=False)

    assert fine_products.dem.parent != coarse_products.dem.parent
    assert coarse_products.dem.is_file() and coarse_products.record.is_file()
    assert fine_products.dem.read_bytes() == fine_bytes
    assert coarse_products.dem.read_bytes() != fine_bytes
    with rasterio.open(fine_products.dem) as fine_raster, rasterio.open(coarse_products.dem) as coarse_raster:
        assert fine_raster.shape == (2, 4) and coarse_raster.shape == (1, 2)

    coarse_products.dem.write_bytes(b"stale")
    prepare_surface_from(coarse.surface_preparation, coarse, coarse_products, overwrite=True)
    assert coarse_products.dem.read_bytes() != b"stale"
    assert fine_products.dem.read_bytes() == fine_bytes


def test_a_product_left_at_the_old_unsuffixed_location_is_not_found_or_reused(tmp_path):
    """No fallback to the old ``surface/dem.tif``: the old directory was written from whichever resolution ran last."""
    cfg = surface_config(tmp_path, [[1, 3, 5, 7], [1, 3, 5, 7]], target=2, cols=2, rows=1)
    products = SurfaceProducts.for_system(cfg)
    old = Path(cfg.system_directory) / "surface"
    old.mkdir(parents=True, exist_ok=True)
    (old / "dem.tif").write_bytes(b"written for another resolution")
    (old / "record.json").write_text("{}")

    analysis_path = tmp_path / "analysis"
    flag = analysis_path / "_status" / "a_setup_complete.flag"
    flag.parent.mkdir(parents=True)
    flag.write_text("setup complete\n")
    output = analysis_path / "sims" / "event_index.0" / "summary.txt"
    output.parent.mkdir(parents=True)
    output.write_text("previous scenario output\n")

    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    figures = plt.get_fignums()
    plotting = TRITONSWMM_system_plotting(SimpleNamespace(cfg_system=cfg, sys_paths=None))
    for plot in (plotting.processed_dem, plotting.dem_and_mannings):
        with pytest.raises(ProcessingError) as error:
            plot()
        assert str(products.dem) in str(error.value)
        assert "Re-run system setup for this analysis to rebuild the prepared surface." in str(error.value)
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
    assert plt.get_fignums() == figures

    assert not products.dem.exists() and not products.record.exists()
    prepare_surface_from(cfg.surface_preparation, cfg, products, overwrite=False)
    with rasterio.open(products.dem) as raster:
        assert raster.shape == (1, 2)
    assert (old / "dem.tif").read_bytes() == b"written for another resolution"
    assert flag.read_bytes() == before[flag]
    assert output.read_bytes() == before[output]


@pytest.mark.parametrize(
    "resolution,token", [(3.5, "3.50"), (10.001, "10.001"), (10.004, "10.004"), (2.675, "2.675"), (2.67, "2.67")]
)
def test_the_systems_three_ascii_names_use_the_token(tmp_path, resolution, token):
    from hhemt.system import TRITONSWMM_system

    cfg = _system_cfg_dict(tmp_path, tmp_path / "system", tmp_path / "software", resolution)
    cfg_yaml = tmp_path / "system_config.yaml"
    cfg_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))
    paths = TRITONSWMM_system(cfg_yaml).sys_paths
    assert paths.dem_processed.name == f"elevation_{token}m.dem"
    assert paths.dem_storage_filled_processed.name == f"elevation_{token}m_storage_filled.dem"
    assert paths.mannings_processed.name == f"mannings_{token}m.dem"


def test_the_eda_reader_finds_the_dem_of_its_own_resolution_only(tmp_path, monkeypatch):
    from hhemt.eda._context import load_eda_context

    system_dir = tmp_path / "system"
    system_dir.mkdir()
    root = tmp_path / "analysis"
    root.mkdir()
    (root / "cfg_analysis.yaml").write_text("{}\n")
    (root / "cfg_system.yaml").write_text("{}\n")
    with rasterio.open(
        system_dir / "elevation_10.004m.dem",
        "w",
        driver="GTiff",
        height=1,
        width=1,
        count=1,
        dtype="float64",
        crs="EPSG:3857",
        transform=from_origin(0, 1, 1, 1),
    ) as raster:
        raster.write(np.ones((1, 1)), 1)

    def read(resolution):
        def stand_in(path, model, existence=None):
            if path.name == "cfg_system.yaml":
                return SimpleNamespace(system_directory=system_dir, target_dem_resolution=resolution)
            return SimpleNamespace(toggle_sensitivity_analysis=False)

        return stand_in

    monkeypatch.setattr("hhemt.config.loaders.yaml_to_model", read(10.004))
    assert load_eda_context(root).triton_dem is not None
    monkeypatch.setattr("hhemt.config.loaders.yaml_to_model", read(10.001))
    assert load_eda_context(root).triton_dem is None
