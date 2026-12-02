"""Reviewer tests for the surface cutover: the system configuration reads the ``surface_preparation`` stanza.

Property: the loader takes the surface inputs from the stanza, and the single-DEM setting ``DEM_fullres`` is not
a setting. Class: any system config that names ``DEM_fullres`` instead of a stanza, and any config that
leaves the vertical reference out. Why it is required: a config that still names ``DEM_fullres`` would
otherwise load with no stanza and be prepared by nothing. What kills it: keeping ``DEM_fullres`` on the
model, or dropping the stanza field or the required vertical reference. A second correct implementation under
which it still passes: one that refuses ``DEM_fullres`` through a dedicated message rather than the
model's unknown-field refusal.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from hhemt.config.system import system_config
from tests.test_per_member_system_configs import _minimal_system_dict


def test_the_loader_reads_the_stanza_and_refuses_the_retired_single_dem_setting(tmp_path):
    cfg = _minimal_system_dict(tmp_path)
    loaded = system_config.model_validate(cfg)
    assert [source.name for source in loaded.surface_preparation.sources] == ["dem"]
    assert loaded.surface_preparation.sources[0].path == tmp_path / "inputs" / "dem.tif"
    assert not hasattr(loaded, "DEM_fullres")

    with_dem_fullres = dict(cfg)
    with_dem_fullres["DEM_fullres"] = with_dem_fullres.pop("surface_preparation")["sources"][0]["path"]
    with pytest.raises(ValidationError) as refusal:
        system_config.model_validate(with_dem_fullres)
    assert "DEM_fullres" in str(refusal.value)


def test_a_system_config_without_a_vertical_reference_is_refused(tmp_path):
    cfg = _minimal_system_dict(tmp_path)
    cfg.pop("crs_epsg", None)
    cfg["crs"] = {"horizontal_epsg": 6440}
    with pytest.raises(ValidationError) as refusal:
        system_config.model_validate(cfg)
    assert "vertical_epsg" in str(refusal.value)
