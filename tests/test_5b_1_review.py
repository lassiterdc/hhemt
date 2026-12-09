"""Preflight reports, never crashes, when the land-use inputs are unset."""

from __future__ import annotations

from hhemt.surface.runner import year_inputs
from hhemt.validation import ValidationResult, _validate_data_years
from tests.test_surface_data_years import INTERVALS, _cfg


def test_preflight_data_year_check_tolerates_unset_landuse_inputs(tmp_path):
    cfg = _cfg(tmp_path, acknowledged=INTERVALS)
    cfg.toggle_use_constant_mannings = False
    cfg.landuse_raster = None
    cfg.landuse_lookup_file = None
    result = ValidationResult()
    _validate_data_years(cfg, result)
    assert result.is_valid
    assert {row.role for row in year_inputs(cfg.surface_preparation, cfg)} == {"elevation", "footprints"}
