"""A setup with no TRITON-family adapter still writes the unfilled ASCII DEM that the grid and background readers need.

Those readers (the grid header, the system overview, the EDA DEM) read ``elevation_{token}m.dem`` for every system,
so a SWMM-only setup must write it, and the Manning's file when Manning's is not constant. The storage-filled DEM and
the footprint-treated DEM belong to an enabled adapter and are never written for such a setup.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from hhemt.adapters import _triton_family
from hhemt.surface.locator import SurfaceProducts
from tests.test_surface_storage_fill import _filled, _system, terrain  # noqa: F401 -- ``terrain`` is a fixture


def test_a_swmm_only_setup_writes_the_unfilled_ascii_dem_and_no_filled_or_treated_file(terrain, tmp_path):  # noqa: F811
    cfg, storage, data = terrain
    cfg.surface_preparation.storage = storage
    system = _system(tmp_path, cfg, ("swmm",))

    system.process_system_level_inputs()

    paths = system.sys_paths
    np.testing.assert_array_equal(np.loadtxt(paths.dem_processed, skiprows=6), data)
    assert paths.dem_processed.with_suffix(".dem.source.sha256").is_file()
    assert not paths.dem_storage_filled_processed.exists()
    assert not paths.mannings_processed.exists()  # constant Manning's: no file for any system
    written = sorted(p.name for p in cfg.system_directory.glob("*.dem*"))
    assert written == [paths.dem_processed.name, paths.dem_processed.name + ".source.sha256"]
    # The products themselves are prepared as ever, whatever adapter reads them.
    assert SurfaceProducts.for_system(cfg).dem.is_file()


def test_a_second_swmm_only_setup_rewrites_nothing(terrain, tmp_path, monkeypatch):  # noqa: F811
    cfg, _, _ = terrain
    system = _system(tmp_path, cfg, ("swmm",))
    system.process_system_level_inputs()
    writes = Counter()
    original = _triton_family.write_triton_grid

    def count(raster, path, **kwargs):
        writes[path] += 1
        original(raster, path, **kwargs)

    monkeypatch.setattr(_triton_family, "write_triton_grid", count)
    system.process_system_level_inputs()

    assert writes == {}


def test_a_coupled_setup_still_writes_its_storage_filled_dem_beside_the_unfilled_one(terrain, tmp_path):  # noqa: F811
    """Control: the split moves only the system-wide grids; an enabled adapter keeps writing its own DEM."""
    cfg, storage, data = terrain
    cfg.surface_preparation.storage = storage
    system = _system(tmp_path, cfg, ("tritonswmm", "swmm"))

    system.process_system_level_inputs()

    paths = system.sys_paths
    np.testing.assert_array_equal(np.loadtxt(paths.dem_processed, skiprows=6), data)
    np.testing.assert_array_equal(np.loadtxt(paths.dem_storage_filled_processed, skiprows=6), _filled(data))
