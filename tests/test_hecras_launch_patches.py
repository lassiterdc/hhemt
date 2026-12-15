"""Launch patches of the Norfolk HEC-RAS ensemble, upstreamed: the Manning option, the image-stage hpc fallback, the
preparation-stage script, the Arch shape name and the orifice surrogate's loss bound.

Every check runs on stand-ins or small generated rasters; no Wine, image or solver runs.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import hhemt.system  # noqa: F401
from hhemt import run_simulation, validation, water_level_boundary
from hhemt.adapters import _hecras_family as family
from hhemt.adapters import _hecras_pipe as pipe
from hhemt.adapters import registry
from hhemt.config.system import system_config
from hhemt.exceptions import ConfigurationError
from hhemt.surface.locator import SurfaceProducts
from hhemt.validation import ValidationResult

SRC = Path(__file__).resolve().parents[1] / "src" / "hhemt" / "adapters"


# --- hecras_mannings ---------------------------------------------------------------------------------------------


def _cfg(tmp_path, **overrides):
    values = {
        "system_directory": tmp_path,
        "target_dem_resolution": 10.0,
        "toggle_use_constant_mannings": False,
        "constant_mannings": None,
        "dem_outside_watershed_height": 100.0,
        "hecras_mannings": "raster_mean",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _write_raster(path: Path, array) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="float32",
        transform=from_origin(0, 10, 1, 1),
        nodata=-9999.0,
    ) as dst:
        dst.write(array.astype("float32"), 1)


def _surface(cfg, roughness, dem):
    products = SurfaceProducts.for_system(cfg)
    _write_raster(products.roughness, np.array(roughness, dtype="f4"))
    _write_raster(products.dem, np.array(dem, dtype="f4"))


def test_raster_mean_averages_roughness_over_cells_below_the_outside_watershed_height(tmp_path):
    cfg = _cfg(tmp_path)
    # The 0.5 cell sits at the burned outside-watershed height and the nodata cell is not positive: neither enters
    # the mean, so a mean over every cell or over every positive cell would differ from 0.03.
    _surface(cfg, [[0.02, 0.04], [0.5, -9999.0]], [[1.0, 2.0], [100.0, 3.0]])
    assert family._constant_mannings(cfg) == pytest.approx(0.03)


def test_raster_mean_without_a_height_takes_every_valid_cell(tmp_path):
    cfg = _cfg(tmp_path, dem_outside_watershed_height=None)
    _surface(cfg, [[0.02, 0.04], [0.06, 0.08]], [[1.0, 2.0], [100.0, 3.0]])
    assert family._constant_mannings(cfg) == pytest.approx(0.05)


def test_raster_mean_with_no_wet_cell_is_refused(tmp_path):
    cfg = _cfg(tmp_path)
    _surface(cfg, [[0.02, 0.04]], [[100.0, 200.0]])
    with pytest.raises(ConfigurationError, match="hecras_mannings"):
        family._constant_mannings(cfg)


def test_a_manning_raster_is_refused_unless_raster_mean_is_chosen(tmp_path):
    cfg = _cfg(tmp_path, hecras_mannings="refuse")
    _surface(cfg, [[0.02]], [[1.0]])
    with pytest.raises(ConfigurationError, match="hecras_mannings"):
        family._constant_mannings(cfg)


def test_a_constant_wins_whatever_hecras_mannings_says(tmp_path):
    cfg = _cfg(tmp_path, toggle_use_constant_mannings=True, constant_mannings=0.035)
    assert family._constant_mannings(cfg) == 0.035


def test_hecras_mannings_defaults_to_refuse_and_documents_the_confound():
    field = system_config.model_fields["hecras_mannings"]
    assert field.default == "refuse"
    description = field.description.lower()
    assert "confound" in description and "raster_mean" in description


def test_preflight_refuses_a_manning_raster_without_the_option_not_at_solve(monkeypatch):
    monkeypatch.setattr(
        validation, "_licensed_adapter_descriptors", lambda _cfg: iter([("hecras2d", registry.descriptor("hecras2d"))])
    )
    monkeypatch.setattr(water_level_boundary, "boundary_records_for", lambda _a, _s: ((), ()))
    cfg_analysis = SimpleNamespace(adapter_keys=["hecras2d"], open_boundaries=0, open_boundaries_by_adapter={})

    def fields(**system):
        result = ValidationResult()
        cfg_system = SimpleNamespace(hecras_mesh=SimpleNamespace(mode="grid_matched"), **system)
        validation._validate_adapter_capabilities(cfg_system, cfg_analysis, result)
        return [error.field for error in result.errors]

    assert fields(toggle_use_constant_mannings=False, hecras_mannings="refuse") == ["system.hecras_mannings"]
    assert fields(toggle_use_constant_mannings=False, hecras_mannings="raster_mean") == []
    assert fields(toggle_use_constant_mannings=True, hecras_mannings="refuse") == []


# --- run_image_stage reads the hpc config from the linked analysis -----------------------------------------------


class _Resolved(Exception):
    pass


def _spec_seen_by_run_image_stage(monkeypatch, system):
    seen = []

    def record(cfg_hpc):
        seen.append(cfg_hpc)
        raise _Resolved

    monkeypatch.setattr(run_simulation, "resolve_container_spec", record)
    with pytest.raises(_Resolved):
        run_simulation.run_image_stage(
            system, "hecras2d", "prepare", image="a" * 64, executable="x", logfile=Path("l"), workdir=Path("w")
        )
    return seen


def test_run_image_stage_falls_back_to_the_linked_analysis_hpc_config(monkeypatch):
    hpc = object()
    system = SimpleNamespace(cfg_system=None, _analysis=SimpleNamespace(cfg_hpc_system=hpc))
    assert _spec_seen_by_run_image_stage(monkeypatch, system) == [hpc]


def test_run_image_stage_prefers_the_systems_own_hpc_config(monkeypatch):
    own, linked = object(), object()
    system = SimpleNamespace(cfg_hpc_system=own, _analysis=SimpleNamespace(cfg_hpc_system=linked))
    assert _spec_seen_by_run_image_stage(monkeypatch, system) == [own]


# --- the preparation stage ----------------------------------------------------------------------------------------


def test_prepare_script_repoints_the_prefix_gdal_symlink_after_finding_python_and_before_running_it():
    script = family.prepare_stage_script(Path("/tmp/job"), "p.json")
    find, relink, run = (script.index(text) for text in ("find ", "ln -sfn", "xvfb-run"))
    assert find < relink < run
    assert '"$WP/drive_c/Program Files (x86)/HEC/HEC-RAS/7.0.2/GDAL" "$(dirname "$PY")/GDAL"' in script


def _function_source(text: str, name: str) -> str:
    start = text.index(f"def {name}(")
    return text[start : text.index("\ndef ", start + 1)]


def test_associate_terrain_registers_the_layer_and_does_not_call_the_pythonnet_association():
    text = (SRC / "hecras_prepare.py.in").read_text()
    code = _function_source(text, "_associate_terrain").split('"""')[2]  # after the docstring
    assert "RasMap.add_terrain_layer(" in code
    assert "associate_geometry_layers(" not in code
    # The attrs step is what writes the association, so it must stay.
    assert "_associate_terrain_attrs" in text


# --- the pipe translator ------------------------------------------------------------------------------------------


def test_arch_conduits_use_the_hecras_shape_name_arch():
    assert pipe.CONDUIT_SHAPES["ARCH"][0] == "Arch"


def _full_bore_capacity_ratio(discharge, diameter):
    area = math.pi / 4.0 * diameter**2
    span, rise, entrance = pipe.orifice_surrogate(area, diameter, discharge)
    friction = (
        2.0
        * pipe._GRAVITY
        * pipe.ORIFICE_SURROGATE_MANNINGS_N**2
        * pipe.ORIFICE_SURROGATE_LENGTH_M
        / (area / (2.0 * (span + rise))) ** (4.0 / 3.0)
    )
    # Flow at one head scales with 1/sqrt(total loss coefficient): SWMM's orifice has 1/Cd**2, the Box 1 + Ke + F.
    return entrance, math.sqrt((1.0 / discharge**2) / (1.0 + entrance + friction))


def test_orifice_entrance_loss_is_bounded_at_one_and_norfolk_756_exceeds_swmm_by_about_eight_percent():
    entrance, ratio = _full_bore_capacity_ratio(0.65, 0.457)  # Norfolk 756
    assert entrance == 1.0
    assert 1.06 < ratio < 1.10


def test_orifice_loss_below_the_bound_still_reproduces_swmm_full_bore_head_loss():
    entrance, ratio = _full_bore_capacity_ratio(0.9, 0.457)
    assert 0.0 < entrance < 1.0
    assert ratio == pytest.approx(1.0)
