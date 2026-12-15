"""K7 (DR-9): the land-cover association and the per-cell n check of the staged HEC-RAS preparation script.

Each of the five conditions of a passing check has a test that fails when only that condition is violated, and the
association is proved to be four fixed-length byte-string attributes written before CompleteGeometry.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import h5py
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from hhemt.adapters import _hecras_family as family

ATTRIBUTES = ("Land Cover Filename", "Land Cover Layername", "Land Cover File Date", "Land Cover Date Last Modified")


@pytest.fixture
def prep(monkeypatch):
    stub = ModuleType("ras_commander")
    stub.ras = SimpleNamespace(ras_exe_path="C:/HEC/Ras.exe")
    monkeypatch.setitem(sys.modules, "ras_commander", stub)
    source = Path(family.__file__).with_name("hecras_prepare.py.in")
    loader = importlib.machinery.SourceFileLoader("hecras_prepare_under_test_k7", str(source))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


_CELLS = [(x, y) for y in (15.0, 5.0) for x in (5.0, 15.0, 25.0, 35.0)]
_CLASSES = np.array([[1, 1, 2, 2], [1, 1, 2, 2]], dtype="u1")
_CLASS_N, _BASE = {1: 0.02, 2: 0.05}, 0.035
_RIGHT = [0.02, 0.02, 0.05, 0.05] * 2


def _compare(prep, found, classes=_CLASSES, class_n=_CLASS_N, base=_BASE, cells=_CELLS):
    return prep.compare_landcover_n(
        np.asarray(cells, dtype="f8").reshape(-1, 2), found, classes, class_n, base,
        x_min=0.0, y_max=20.0, cell_size=10.0,
    )  # fmt: skip


def test_the_right_n_in_every_cell_passes_all_five_conditions(prep):
    result = _compare(prep, _RIGHT)
    assert result["passed"] and result["failed_conditions"] == []


def test_condition_1_zero_cells_fail(prep):
    result = _compare(prep, [], cells=[])
    assert not result["passed"] and "cells_total is 0" in result["failed_conditions"]


def test_condition_2_one_cell_not_checked_fails_alone(prep):
    found = list(_RIGHT)
    found[3] = float("nan")
    result = _compare(prep, found)
    assert result["mismatches"] == 0
    assert result["failed_conditions"] == ["cells_checked != cells_total"]


def test_condition_3_one_wrong_cell_fails_alone(prep):
    found = list(_RIGHT)
    found[5] = 0.05
    result = _compare(prep, found)
    assert result["mismatches"] == 1 and result["failed_conditions"] == ["mismatches != 0"]


def test_condition_3_swapped_classes_fail_though_the_distinct_values_are_the_same(prep):
    swapped = [0.05, 0.05, 0.02, 0.02] * 2
    assert set(swapped) == set(_RIGHT)
    assert not _compare(prep, swapped)["passed"]


def test_condition_4_a_single_class_layer_fails_though_every_cell_carries_its_n(prep):
    # one uniform, discriminating n (0.02 != base 0.035) that a single class satisfies cell by cell
    result = _compare(prep, [0.02] * 8, classes=np.ones((2, 4), dtype="u1"), class_n={1: 0.02})
    assert result["mismatches"] == 0 and result["cells_checked"] == result["cells_total"] == 8
    assert result["cells_discriminating"] == 8
    assert result["failed_conditions"] == ["classes_seen == classes_in_layer >= 2 does not hold"]


def test_condition_4_a_class_of_the_layer_absent_from_every_checked_cell_fails(prep):
    found = [0.02, 0.02, float("nan"), float("nan")] * 2
    result = _compare(prep, found)
    assert (result["classes_seen"], result["classes_in_layer"]) == (1, 2) and not result["passed"]


def test_condition_5_a_layer_whose_n_equals_the_base_n_has_no_discriminating_cell(prep):
    result = _compare(prep, [_BASE] * 8, class_n={1: _BASE, 2: _BASE})
    assert result["mismatches"] == 0 and result["classes_seen"] == result["classes_in_layer"] == 2
    assert result["failed_conditions"] == ["cells_discriminating is 0"]


def _geometry(tmp_path, found, virtual_n=9.0, cell_count=8):
    with rasterio.open(
        tmp_path / "LandCover.tif", "w", driver="GTiff", height=2, width=4, count=1, dtype="uint8",
        transform=from_origin(0.0, 20.0, 10.0, 10.0),
    ) as dst:  # fmt: skip
        dst.write(_CLASSES, 1)
    (tmp_path / "classes.json").write_text(
        json.dumps({"classes": [{"id": i, "name": str(i), "mannings_n": n} for i, n in _CLASS_N.items()]})
    )
    (tmp_path / "proj.prj").write_text("")
    with h5py.File(tmp_path / "proj.g01.hdf", "w") as hdf:
        area = hdf.create_group("Geometry/2D Flow Areas/Perimeter 1")
        area.create_dataset("Cells Center Coordinate", data=np.array([*_CELLS, (900.0, 900.0)]))
        area.create_dataset("Cells Center Manning's n", data=np.array([*found, virtual_n], dtype="f4"))
        hdf["Geometry/2D Flow Areas"].create_dataset(
            "Attributes", data=np.array([(b"Perimeter 1", cell_count)], dtype=[("Name", "S16"), ("Cell Count", "i4")])
        )
    return {
        "stage": "shared_build",
        "project_dir": str(tmp_path),
        "geometry": "01",
        "landcover_hdf": "x",
        "landcover_raster": str(tmp_path / "LandCover.tif"),
        "landcover_classes": str(tmp_path / "classes.json"),
        "landcover_base_n": _BASE,
    }


def test_the_population_is_the_cell_count_rows_so_a_virtual_row_does_not_fail_the_check(prep, tmp_path):
    detail = prep._check_landcover_n(_geometry(tmp_path, _RIGHT))
    assert detail["passed"] and detail["cells_total"] == 8 and detail["phase"] == "shared"


def test_the_check_raises_in_the_shared_phase_and_in_the_event_phase(prep, tmp_path):
    params = _geometry(tmp_path, [_BASE] * 8)
    with pytest.raises(RuntimeError, match="shared phase"):
        prep._check_landcover_n(params)
    with pytest.raises(RuntimeError, match="event phase"):
        prep._check_landcover_n({**params, "stage": "event_prepare"})


def test_the_association_precedes_complete_geometry_and_the_check_follows_it_in_both_stages(prep):
    shared = prep.SHARED_STEPS
    assert shared.index("associate_landcover") < shared.index("complete_geometry") < shared.index("check_landcover_n")
    assert prep.EVENT_STEPS.index("preprocess_plan") < prep.EVENT_STEPS.index("check_landcover_n")
    assert prep._CALLS["check_landcover_n"] is prep._check_landcover_n


def _association_case(tmp_path):
    (tmp_path / "proj.prj").write_text("")
    with h5py.File(tmp_path / "proj.g01.hdf", "w") as hdf:
        hdf.create_group("Geometry")
    layer = tmp_path / "Land Classification"
    layer.mkdir()
    (layer / "LandCover.hdf").write_bytes(b"x")
    return {"project_dir": str(tmp_path), "geometry": "01", "landcover_hdf": str(layer / "LandCover.hdf")}


def test_all_four_attributes_are_stored_as_fixed_length_bytes_and_read_back(prep, tmp_path):
    detail = prep._associate_landcover(_association_case(tmp_path))
    assert set(detail["attributes"]) == set(ATTRIBUTES)
    with h5py.File(tmp_path / "proj.g01.hdf", "r") as hdf:
        for name in ATTRIBUTES:
            stored = hdf["Geometry"].attrs[name]
            assert isinstance(stored, np.bytes_) and stored.dtype.kind == "S"
            assert not hdf["Geometry"].attrs.get_id(name).dtype.kind == "O"


def test_a_variable_length_string_attribute_fails_the_step(prep, tmp_path, monkeypatch):
    params = _association_case(tmp_path)
    real = h5py.AttributeManager.__setitem__
    monkeypatch.setattr(
        h5py.AttributeManager, "__setitem__", lambda s, n, v: real(s, n, v.decode() if isinstance(v, bytes) else v)
    )
    with pytest.raises(RuntimeError, match="fixed-length byte string"):
        prep._associate_landcover(params)
