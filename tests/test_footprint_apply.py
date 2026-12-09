"""AC-F2-1: the adapter-owned treated DEM, the kind refusal and the covered-coupling-node refusal (DR-9, DR-10)."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import TypeAdapter

from hhemt import analysis as analysis_module
from hhemt import scenario as scenario_module
from hhemt import validation
from hhemt.adapters import _triton_family, base, registry
from hhemt.exceptions import ConfigurationError
from hhemt.surface.config import FootprintTreatment
from hhemt.surface.locator import SurfaceProducts
from tests.test_surface_footprints import _cfg, _prepare

# The fixture system: two 2 m target cells, DEM values [2, 6] and footprint fractions [0.5, 0.0].
SYSTEM_DEM = [2.0, 6.0]


def treatment(kind="raise_by_height", threshold=0.5, **parameter):
    if kind == "raise_by_height":
        parameter.setdefault("height_m", 3)
    if kind == "raise_to_elevation":
        parameter.setdefault("elevation_m", 40)
    return TypeAdapter(FootprintTreatment).validate_python(
        {"kind": kind, "area_fraction_threshold": threshold, **parameter}
    )


def stand_ins(tmp_path, footprint_treatment, *, enabled=("triton",)):
    """A prepared fixture system, the system stand-in TRITON's writers read, and an analysis with the treatment."""
    cfg = _cfg(tmp_path)
    _prepare(cfg)
    system = SimpleNamespace(
        cfg_system=cfg,
        enabled_adapter_keys=enabled,
        sys_paths=SimpleNamespace(
            dem_processed=tmp_path / "system" / "elevation_2.00m.dem",
            mannings_processed=tmp_path / "system" / "mannings_2.00m.dem",
        ),
    )
    analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(footprint_treatment=footprint_treatment, adapter_keys=list(enabled)),
        analysis_paths=SimpleNamespace(analysis_dir=tmp_path / "analysis"),
    )
    return system, analysis


def grid_values(path):
    """The cell values of an ESRI-ASCII DEM, header skipped, north row first."""
    rows = path.read_text().splitlines()[6:]
    return [float(value) for row in rows for value in row.split()]


# --- the descriptor field (DR-9) -------------------------------------------------------------------------------


def test_the_triton_family_declares_both_raise_kinds_and_not_remove():
    for key in ("triton", "tritonswmm"):
        assert registry.descriptor(key).footprint_treatments == {"raise_by_height", "raise_to_elevation"}
    assert registry.descriptor("swmm").footprint_treatments == frozenset()


def test_footprint_treatments_is_a_frozenset_of_the_known_kinds():
    descriptor = registry.descriptor("triton")
    assert base.FOOTPRINT_TREATMENT_KINDS == {"raise_by_height", "raise_to_elevation", "remove"}
    assert replace(descriptor, footprint_treatments=frozenset({"remove"})).footprint_treatments == {"remove"}
    with pytest.raises(ValueError, match="unknown kind"):
        replace(descriptor, footprint_treatments=frozenset({"demolish"}))
    with pytest.raises(ValueError, match="must be a frozenset"):
        replace(descriptor, footprint_treatments=["remove"])


# --- the adapter-owned treated DEM (DR-10) ---------------------------------------------------------------------


def test_raise_by_height_raises_covered_cells_and_leaves_every_other_cell_equal_to_the_system_file(tmp_path):
    system, analysis = stand_ins(tmp_path, treatment("raise_by_height", 0.5, height_m=3))
    _triton_family.write_triton_inputs(system, analysis, "triton")

    system_file = system.sys_paths.dem_processed
    adapter_file = tmp_path / "analysis" / "adapter_inputs" / "triton" / system_file.name
    assert _triton_family.triton_dem_path(system, analysis, "triton") == adapter_file
    assert grid_values(system_file) == SYSTEM_DEM
    assert grid_values(adapter_file) == [SYSTEM_DEM[0] + 3, SYSTEM_DEM[1]]
    assert adapter_file.read_text().splitlines()[:6] == system_file.read_text().splitlines()[:6]


def test_raise_to_elevation_sets_covered_cells_to_the_elevation(tmp_path):
    system, analysis = stand_ins(tmp_path, treatment("raise_to_elevation", 0.5, elevation_m=40))
    _triton_family.write_triton_inputs(system, analysis, "triton")
    assert grid_values(_triton_family.triton_dem_path(system, analysis, "triton")) == [40.0, SYSTEM_DEM[1]]


def test_the_threshold_decides_which_cells_are_covered(tmp_path):
    system, analysis = stand_ins(tmp_path, treatment("raise_by_height", 0.6))
    _triton_family.write_triton_inputs(system, analysis, "triton")
    assert grid_values(_triton_family.triton_dem_path(system, analysis, "triton")) == SYSTEM_DEM


def test_each_adapter_owns_its_own_treated_file(tmp_path):
    system, analysis = stand_ins(tmp_path, treatment(), enabled=("triton", "tritonswmm"))
    for key in ("triton", "tritonswmm"):
        _triton_family.write_triton_inputs(system, analysis, key)
    paths = {_triton_family.triton_dem_path(system, analysis, key) for key in ("triton", "tritonswmm")}
    assert len(paths) == 2
    assert all(path.exists() for path in paths)


def test_the_treated_dem_is_rebuilt_when_the_treatment_changes_and_the_system_file_is_kept(tmp_path):
    system, analysis = stand_ins(tmp_path, treatment("raise_by_height", 0.5, height_m=3))
    _triton_family.write_triton_inputs(system, analysis, "triton")
    system_bytes = system.sys_paths.dem_processed.read_bytes()
    analysis.cfg_analysis.footprint_treatment = treatment("raise_by_height", 0.5, height_m=10)
    _triton_family.write_triton_inputs(system, analysis, "triton")
    assert grid_values(_triton_family.triton_dem_path(system, analysis, "triton")) == [12.0, 6.0]
    assert system.sys_paths.dem_processed.read_bytes() == system_bytes


def test_the_coverage_figures_are_written_beside_the_adapter_inputs(tmp_path):
    system, analysis = stand_ins(tmp_path, treatment("raise_by_height", 0.5))
    _triton_family.write_triton_inputs(system, analysis, "triton")
    assert (tmp_path / "analysis" / "adapter_inputs" / "footprint_coverage.json").exists()


def test_no_treatment_leaves_the_system_file_as_the_only_dem(tmp_path):
    system, analysis = stand_ins(tmp_path, None)
    _triton_family.write_triton_inputs(system, analysis, "triton")
    assert _triton_family.triton_dem_path(system, analysis, "triton") == system.sys_paths.dem_processed
    adapter_inputs = tmp_path / "analysis" / "adapter_inputs" / "triton"
    assert sorted(path.name for path in adapter_inputs.iterdir()) == ["terrain.json"]


def test_remove_is_applied_by_no_triton_adapter(tmp_path):
    system, analysis = stand_ins(tmp_path, treatment("remove", 0.5))
    assert _triton_family.footprint_treatment_for(analysis, "triton") is None
    assert _triton_family.triton_dem_path(system, analysis, "triton") == system.sys_paths.dem_processed


def test_a_fraction_raster_off_the_dem_grid_is_refused(tmp_path):
    system, analysis = stand_ins(tmp_path, treatment())
    products = SurfaceProducts.for_system(system.cfg_system)
    from hhemt.surface.aggregate import read_product

    dem, fraction = read_product(products.dem), read_product(products.footprint_fraction)
    with pytest.raises(ConfigurationError, match="not on the DEM's grid"):
        _triton_family.treated_dem_values(dem, fraction.isel(x=slice(0, 1)), treatment())


@pytest.mark.parametrize(
    ("footprint_treatment", "expected"),
    [
        (treatment("raise_by_height", 0.5, height_m=3), [[4.0, np.nan, 5.0]]),
        (treatment("raise_to_elevation", 0.5, elevation_m=40), [[40.0, np.nan, 5.0]]),
    ],
)
def test_a_covered_cell_with_no_dem_value_keeps_no_value_under_both_kinds(footprint_treatment, expected):
    import xarray as xr

    dem = xr.DataArray(np.array([[1.0, np.nan, 5.0]]), dims=("y", "x"))
    fraction = xr.DataArray(np.array([[1.0, 1.0, 0.0]]), dims=("y", "x"))
    treated = _triton_family.treated_dem_values(dem, fraction, footprint_treatment)
    np.testing.assert_array_equal(treated.values, np.array(expected))


# --- the cfg names the adapter-owned DEM -----------------------------------------------------------------------


def rendered_dem(tmp_path, monkeypatch, footprint_treatment, *, coupled, enabled=("triton", "tritonswmm")):
    """The DEM the scenario's cfg generator renders into its mapping, and the scenario stand-in that rendered it."""
    from hhemt import scenario as scenario_module
    from tests.test_scenario_boundary_guards import _scenario_for_coupled_cfg

    sha = "a146fb6ed7c22790fb9a15ff854c446db4519ad2"
    scen, _cfg_path = _scenario_for_coupled_cfg(
        tmp_path, monkeypatch, rim_from_dem=False, environment="container", branch_key=sha, recorded_sha=sha
    )
    scen._analysis.cfg_analysis.footprint_treatment = footprint_treatment
    scen._analysis.analysis_paths = SimpleNamespace(analysis_dir=tmp_path / "analysis")
    scen._system.enabled_adapter_keys = enabled
    seen = {}
    real = scenario_module.render_triton_cfg

    def spy(mapping, *, coupled):
        seen.update(mapping)
        return real(mapping, coupled=coupled)

    monkeypatch.setattr(scenario_module, "render_triton_cfg", spy)
    if coupled:
        scen._generate_TRITON_SWMM_cfg()
    else:
        scen._generate_TRITON_cfg()
    return seen["DEM"], scen


def adapter_dem(scen, key):
    return (
        scen._analysis.analysis_paths.analysis_dir / "adapter_inputs" / key / scen._system.sys_paths.dem_processed.name
    )


def test_the_coupled_cfg_renders_the_coupled_adapters_own_dem(tmp_path, monkeypatch):
    dem, scen = rendered_dem(tmp_path, monkeypatch, treatment(), coupled=True)
    assert dem == adapter_dem(scen, "tritonswmm")


def test_the_triton_only_cfg_renders_the_triton_adapters_own_dem(tmp_path, monkeypatch):
    dem, scen = rendered_dem(tmp_path, monkeypatch, treatment(), coupled=False)
    assert dem == adapter_dem(scen, "triton")


def test_the_coupled_cfg_of_a_system_that_runs_only_triton_renders_the_triton_adapters_dem(tmp_path, monkeypatch):
    dem, scen = rendered_dem(tmp_path, monkeypatch, treatment(), coupled=True, enabled=("triton",))
    assert dem == adapter_dem(scen, "triton")


def test_a_cfg_renders_the_system_dem_without_a_treatment_or_with_one_no_triton_adapter_applies(tmp_path, monkeypatch):
    for index, footprint_treatment in enumerate((None, treatment("remove", 0.5))):
        for coupled in (True, False):
            root = tmp_path / str(index) / str(coupled)
            root.mkdir(parents=True)
            dem, scen = rendered_dem(root, monkeypatch, footprint_treatment, coupled=coupled)
            assert dem == scen._system.sys_paths.dem_processed


# --- the kind refusal at preflight (DR-10) ---------------------------------------------------------------------


def preflight(cfg_system, *keys, footprint_treatment):
    result = validation.ValidationResult(context="preflight")
    cfg_analysis = SimpleNamespace(adapter_keys=list(keys), footprint_treatment=footprint_treatment)
    validation._validate_footprint_treatment(cfg_system, cfg_analysis, result)
    return result


def test_remove_is_refused_with_triton_listed_and_names_the_adapter(tmp_path):
    result = preflight(_cfg(tmp_path), "triton", footprint_treatment=treatment("remove", 0.5))
    assert len(result.errors) == 1
    assert result.errors[0].field == "analysis.footprint_treatment.kind"
    assert "'triton'" in result.errors[0].message
    assert "'remove'" in result.errors[0].message


def test_a_declared_kind_is_admitted_and_an_adapter_that_reads_no_surface_is_outside_the_refusal(tmp_path):
    cfg = _cfg(tmp_path)
    assert not preflight(cfg, "triton", "tritonswmm", footprint_treatment=treatment()).errors
    assert not preflight(cfg, "swmm", footprint_treatment=treatment("remove", 0.5)).errors


def test_an_adapter_that_declares_remove_is_admitted(tmp_path, monkeypatch):
    capable = replace(registry.descriptor("triton"), key="capable", footprint_treatments=frozenset({"remove"}))
    monkeypatch.setattr(validation, "_licensed_adapter_descriptors", lambda _cfg: [("capable", capable)])
    assert not preflight(_cfg(tmp_path), "capable", footprint_treatment=treatment("remove", 0.5)).errors


def test_the_presence_rule_is_a_preflight_error(tmp_path):
    with_layer = preflight(_cfg(tmp_path / "with"), "triton", footprint_treatment=None)
    without_layer = preflight(
        _cfg(tmp_path / "without", with_footprints=False), "triton", footprint_treatment=treatment()
    )
    assert "requires footprint_treatment" in with_layer.errors[0].message
    assert "names no footprint source" in without_layer.errors[0].message


# --- the covered-coupling-node refusal (DR-10) -----------------------------------------------------------------


def test_nodes_are_listed_by_the_cell_triton_places_them_in():
    header = {"ncols": 2, "nrows": 1, "xllcorner": 0.0, "yllcorner": 0.0, "cellsize": 2.0}
    covered = np.array([[True, False]])
    nodes = [("inside", "1.0", "1.0"), ("clear", "3.0", "1.0"), ("beyond", "9.0", "1.0")]
    assert _triton_family.nodes_in_covered_cells(nodes, header, covered) == [("inside", "1.0", "1.0")]


def coupled_analysis(cfg, monkeypatch, nodes, footprint_treatment):
    cfg.swmm_coupling_mode = "list"
    cfg.swmm_coupling_nodes_file = "nodes.csv"
    cfg.SWMM_model = "model.inp"
    system = SimpleNamespace(cfg_system=cfg, enabled_adapter_keys=("tritonswmm",))
    monkeypatch.setattr(analysis_module, "_systems_run_by", lambda _analysis: [system])
    monkeypatch.setattr(scenario_module, "coupling_candidate_junction_coordinates", lambda *_args: nodes)
    return SimpleNamespace(cfg_analysis=SimpleNamespace(footprint_treatment=footprint_treatment))


def refuse(analysis):
    analysis_module.TRITONSWMM_analysis._refuse_coupling_nodes_in_covered_cells(analysis, overwrite_system_inputs=False)


def test_a_coupling_node_in_a_covered_cell_is_refused_by_name(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    _prepare(cfg)
    analysis = coupled_analysis(
        cfg, monkeypatch, [("node_in", "1.0", "1.0"), ("node_out", "3.0", "1.0")], treatment("raise_by_height", 0.5)
    )
    with pytest.raises(ConfigurationError) as raised:
        refuse(analysis)
    assert raised.value.field == "swmm_coupling_nodes_file"
    assert "node_in" in str(raised.value)
    assert "node_out" not in str(raised.value)


def test_the_analysis_threshold_decides_whether_a_node_is_covered(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    _prepare(cfg)
    refuse(coupled_analysis(cfg, monkeypatch, [("node_in", "1.0", "1.0")], treatment("raise_by_height", 0.6)))


def test_no_treatment_or_a_system_without_list_coupling_is_not_judged(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    _prepare(cfg)
    refuse(coupled_analysis(cfg, monkeypatch, [("node_in", "1.0", "1.0")], None))
    analysis = coupled_analysis(cfg, monkeypatch, [("node_in", "1.0", "1.0")], treatment())
    cfg.swmm_coupling_mode = "all_junctions"
    refuse(analysis)


def test_the_fraction_is_built_in_a_discarded_directory_when_setup_has_not_published_it(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    products = _prepare(cfg)
    published = validation.provisional_footprint_fraction(cfg, reuse=True)
    products.footprint_fraction.unlink()
    before = sorted(products.record.parent.rglob("*"))

    provisional = validation.provisional_footprint_fraction(cfg, reuse=True)

    np.testing.assert_allclose(provisional.values, published.values)
    assert sorted(products.record.parent.rglob("*")) == before
    analysis = coupled_analysis(cfg, monkeypatch, [("node_in", "1.0", "1.0")], treatment())
    with pytest.raises(ConfigurationError, match="node_in"):
        refuse(analysis)
