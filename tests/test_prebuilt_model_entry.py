"""AC-L5-1: the prebuilt-contents descriptor field, the analysis map, its three preflight refusals, the triton and
test-double realizations, the RO-Crate dataset-license record and the publish finding (DR-9, DR-10, DR-15).

Nothing here compiles or runs a solver; the compiled TRITON run is ``tests/test_synth_prebuilt_model_entry.py``.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter, ValidationError

from hhemt import provenance, publishing, validation
from hhemt.adapters import _triton_family, base, registry
from hhemt.bundle._path_policy import (
    _PATH_FIELD_POLICY,
    enumerate_path_fields,
    get_path_field,
    put_path_field,
)
from hhemt.config.analysis import DatasetLicense, PrebuiltModelEntry, analysis_config
from hhemt.exceptions import ConfigurationError
from hhemt.surface.config import FootprintTreatment
from tests.adapter_double import double_adapter
from tests.test_surface_footprints import _cfg

LICENSES = [{"dataset": "terrain", "license": "CC-BY-4.0"}]


def entry(path, licenses=LICENSES):
    return PrebuiltModelEntry(path=path, dataset_licenses=licenses)


def analysis_cfg(entries, *keys, footprint_treatment=None):
    return SimpleNamespace(
        adapter_keys=list(keys), prebuilt_model_directories=entries, footprint_treatment=footprint_treatment
    )


def preflight(cfg_analysis):
    result = validation.ValidationResult(context="preflight")
    validation._validate_prebuilt_model_directories(cfg_analysis, result)
    return result


def remove_treatment():
    return TypeAdapter(FootprintTreatment).validate_python({"kind": "remove", "area_fraction_threshold": 0.5})


# --- the descriptor field (DR-9) -------------------------------------------------------------------------------


def test_triton_declares_the_surface_products_as_prebuilt_and_no_other_adapter_declares_any():
    assert registry.descriptor("triton").prebuilt_contents == {"surface_products"}
    assert registry.descriptor("tritonswmm").prebuilt_contents == frozenset()
    assert registry.descriptor("swmm").prebuilt_contents == frozenset()


def test_the_test_double_declares_surface_products_and_the_swmm_network():
    assert double_adapter.DoubleAdapter().declare().prebuilt_contents == {"surface_products", "swmm_network"}


def test_the_vocabulary_is_the_scenario_inputs_plus_runoff():
    assert base.PREBUILT_CONTENT_KINDS == {member.value for member in base.ScenarioInput} | {"runoff"}


def test_prebuilt_contents_refuses_an_unknown_member_and_a_non_frozenset():
    descriptor = registry.descriptor("triton")
    with pytest.raises(ValueError, match="unknown product"):
        replace(descriptor, prebuilt_contents=frozenset({"weather"}))
    with pytest.raises(ValueError, match="frozenset"):
        replace(descriptor, prebuilt_contents=["surface_products"])
    assert replace(descriptor, prebuilt_contents=frozenset({"runoff"})).prebuilt_contents == {"runoff"}


# --- the analysis map (DR-15) ----------------------------------------------------------------------------------


def test_the_analysis_map_defaults_to_empty_and_holds_entries_keyed_by_adapter(tmp_path):
    factory = analysis_config.model_fields["prebuilt_model_directories"].default_factory
    assert factory is not None
    assert factory() == {}
    assert entry(tmp_path).dataset_licenses == [DatasetLicense(dataset="terrain", license="CC-BY-4.0")]


def test_a_license_with_a_blank_dataset_or_license_or_an_unknown_field_is_refused_at_load(tmp_path):
    with pytest.raises(ValidationError):
        entry(tmp_path, [{"dataset": " ", "license": "CC0-1.0"}])
    with pytest.raises(ValidationError):
        entry(tmp_path, [{"dataset": "terrain", "license": ""}])
    with pytest.raises(ValidationError):
        PrebuiltModelEntry(path=tmp_path, dataset_licenses=LICENSES, note="x")
    with pytest.raises(ValidationError):
        PrebuiltModelEntry(path=tmp_path)


def test_unknown_is_a_legal_license(tmp_path):
    assert entry(tmp_path, [{"dataset": "terrain", "license": "unknown"}]).dataset_licenses[0].license == "unknown"


# --- the three preflight refusals (DR-15) ----------------------------------------------------------------------


def test_a_complete_entry_for_triton_is_admitted(tmp_path):
    assert not preflight(analysis_cfg({"triton": entry(tmp_path)}, "triton")).errors


def test_an_entry_for_an_adapter_with_no_prebuilt_contents_is_refused_by_name(tmp_path):
    result = preflight(analysis_cfg({"swmm": entry(tmp_path)}, "swmm"))
    assert [error.field for error in result.errors] == ["analysis.prebuilt_model_directories[swmm]"]
    assert "'swmm'" in result.errors[0].message


def test_an_entry_for_an_unregistered_key_is_refused(tmp_path):
    result = preflight(analysis_cfg({"nosuch": entry(tmp_path)}))
    assert [error.field for error in result.errors] == ["analysis.prebuilt_model_directories[nosuch]"]


def test_an_entry_with_no_dataset_licenses_is_refused(tmp_path):
    result = preflight(analysis_cfg({"triton": entry(tmp_path, [])}, "triton"))
    assert [error.field for error in result.errors] == ["analysis.prebuilt_model_directories[triton].dataset_licenses"]


def test_a_path_that_does_not_exist_is_refused(tmp_path):
    result = preflight(analysis_cfg({"triton": entry(tmp_path / "missing")}, "triton"))
    assert [error.field for error in result.errors] == ["analysis.prebuilt_model_directories[triton].path"]
    assert str(tmp_path / "missing") in result.errors[0].message


def test_every_refusal_of_a_config_is_reported_together(tmp_path):
    result = preflight(analysis_cfg({"swmm": entry(tmp_path / "missing", [])}, "swmm"))
    assert len(result.errors) == 3


def test_a_config_with_no_map_is_not_judged():
    assert not preflight(SimpleNamespace(adapter_keys=["triton"])).errors


# --- DR-10's third refusal clause, owned here ------------------------------------------------------------------


def footprint_preflight(cfg_system, cfg_analysis):
    result = validation.ValidationResult(context="preflight")
    validation._validate_footprint_treatment(cfg_system, cfg_analysis, result)
    return result


def test_a_surface_adapter_with_a_prebuilt_entry_is_outside_the_footprint_kind_refusal(tmp_path):
    cfg = _cfg(tmp_path)
    refused = footprint_preflight(cfg, analysis_cfg({}, "triton", footprint_treatment=remove_treatment()))
    assert len(refused.errors) == 1
    covered = footprint_preflight(
        cfg, analysis_cfg({"triton": entry(tmp_path)}, "triton", footprint_treatment=remove_treatment())
    )
    assert not covered.errors


def test_an_entry_the_adapter_does_not_declare_prebuilt_does_not_lift_the_footprint_refusal(tmp_path):
    # tritonswmm accepts surface products, declares no prebuilt contents, and does not apply `remove`.
    cfg = _cfg(tmp_path)
    analysis = analysis_cfg({"tritonswmm": entry(tmp_path)}, "tritonswmm", footprint_treatment=remove_treatment())
    assert len(footprint_preflight(cfg, analysis).errors) == 1


def test_a_prebuilt_adapter_applies_no_treatment_and_builds_no_adapter_owned_dem(tmp_path):
    treatment = TypeAdapter(FootprintTreatment).validate_python(
        {"kind": "raise_by_height", "height_m": 3, "area_fraction_threshold": 0.5}
    )
    system = SimpleNamespace(
        cfg_system=SimpleNamespace(), sys_paths=SimpleNamespace(dem_processed=tmp_path / "elevation_2.00m.dem")
    )
    plain = SimpleNamespace(
        cfg_analysis=SimpleNamespace(footprint_treatment=treatment, prebuilt_model_directories={}),
        analysis_paths=SimpleNamespace(analysis_dir=tmp_path / "analysis"),
    )
    prebuilt = SimpleNamespace(
        cfg_analysis=SimpleNamespace(
            footprint_treatment=treatment, prebuilt_model_directories={"triton": entry(tmp_path)}
        ),
        analysis_paths=plain.analysis_paths,
    )
    assert _triton_family.footprint_treatment_for(plain, "triton") is treatment
    assert _triton_family.footprint_treatment_for(prebuilt, "triton") is None
    assert _triton_family.triton_dem_path(system, prebuilt, "triton") == system.sys_paths.dem_processed


# --- the triton realization (DR-15) ----------------------------------------------------------------------------

CFG = 'dem_filename="/system/elevation_2.00m.dem"\n#dem_filename="/commented"\nn_infile="/system/mannings_2.00m.dem"\n'


def scenario_stand_in(tmp_path, *, constant_mannings=False, entries=None):
    sim = tmp_path / "sim"
    sim.mkdir()
    cfg = sim / "TRITON.cfg"
    cfg.write_text(CFG)
    scenario = SimpleNamespace(
        scen_paths=SimpleNamespace(triton_cfg=cfg),
        _system=SimpleNamespace(
            cfg_system=SimpleNamespace(toggle_use_constant_mannings=constant_mannings),
            sys_paths=SimpleNamespace(
                dem_processed=tmp_path / "system" / "elevation_2.00m.dem",
                mannings_processed=tmp_path / "system" / "mannings_2.00m.dem",
            ),
        ),
        _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace(prebuilt_model_directories=entries or {})),
    )
    return scenario, cfg


def prebuilt_directory(tmp_path, names=("elevation_2.00m.dem", "mannings_2.00m.dem")):
    directory = tmp_path / "prebuilt"
    directory.mkdir()
    for name in names:
        (directory / name).write_text(f"contents of {name}\n")
    return directory


def test_the_files_are_copied_into_the_scenario_and_the_active_cfg_lines_name_the_copies(tmp_path):
    directory = prebuilt_directory(tmp_path)
    scenario, cfg = scenario_stand_in(tmp_path, entries={"triton": entry(directory)})
    copied = _triton_family.stage_prebuilt_surface(scenario, "triton")
    target = cfg.parent / _triton_family.PREBUILT_SURFACE_DIR
    assert sorted(path.name for path in copied) == ["elevation_2.00m.dem", "mannings_2.00m.dem"]
    assert (target / "elevation_2.00m.dem").read_text() == "contents of elevation_2.00m.dem\n"
    lines = cfg.read_text().splitlines()
    assert lines[0] == f'dem_filename="{target / "elevation_2.00m.dem"}"'
    assert lines[1] == '#dem_filename="/commented"'
    assert lines[2] == f'n_infile="{target / "mannings_2.00m.dem"}"'


def test_a_constant_mannings_system_copies_the_dem_only(tmp_path):
    directory = prebuilt_directory(tmp_path, names=("elevation_2.00m.dem",))
    scenario, cfg = scenario_stand_in(tmp_path, constant_mannings=True, entries={"triton": entry(directory)})
    assert [path.name for path in _triton_family.stage_prebuilt_surface(scenario, "triton")] == ["elevation_2.00m.dem"]
    assert cfg.read_text().splitlines()[2] == 'n_infile="/system/mannings_2.00m.dem"'


def test_a_directory_missing_a_file_is_refused_naming_it_and_the_cfg_is_left_alone(tmp_path):
    directory = prebuilt_directory(tmp_path, names=("elevation_2.00m.dem",))
    scenario, cfg = scenario_stand_in(tmp_path, entries={"triton": entry(directory)})
    with pytest.raises(ConfigurationError, match="mannings_2.00m.dem"):
        _triton_family.stage_prebuilt_surface(scenario, "triton")
    assert cfg.read_text() == CFG


def test_no_entry_changes_nothing(tmp_path):
    scenario, cfg = scenario_stand_in(tmp_path)
    assert _triton_family.stage_prebuilt_surface(scenario, "triton") == []
    assert cfg.read_text() == CFG
    assert not (cfg.parent / _triton_family.PREBUILT_SURFACE_DIR).exists()


def test_the_triton_adapter_writes_its_cfg_then_stages_the_prebuilt_surface(tmp_path):
    directory = prebuilt_directory(tmp_path)
    scenario, cfg = scenario_stand_in(tmp_path, entries={"triton": entry(directory)})
    scenario._generate_TRITON_cfg = lambda: None
    registry.get("triton").build_inputs(scenario)
    assert str(cfg.parent / _triton_family.PREBUILT_SURFACE_DIR) in cfg.read_text()


# --- the test-double realization (DR-15) -----------------------------------------------------------------------


def test_the_double_copies_a_prebuilt_directory_and_builds_without_one(tmp_path):
    directory = tmp_path / "prebuilt"
    directory.mkdir()
    (directory / "network.inp").write_text("[TITLE]\n")
    adapter = double_adapter.DoubleAdapter()
    with_directory = double_adapter.DoubleScenario(tmp_path / "with", prebuilt=directory)
    adapter.build_inputs(with_directory)
    assert (with_directory.prebuilt_dir / "network.inp").read_text() == "[TITLE]\n"
    without = double_adapter.DoubleScenario(tmp_path / "without")
    adapter.build_inputs(without)
    assert not without.prebuilt_dir.exists()


# --- the RO-Crate record (DR-13, DR-15) ------------------------------------------------------------------------


def records(entries):
    analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(prebuilt_model_directories=entries),
        cfg_hpc_system=SimpleNamespace(container=None),
    )
    return provenance._solver_license_records(analysis, {"triton", "swmm"}, {})


def test_the_crate_records_each_entrys_dataset_licenses_and_links_the_action_to_it(tmp_path):
    two = [{"dataset": "terrain", "license": "CC-BY-4.0"}, {"dataset": "roughness", "license": "unknown"}]
    action_records, entities = records({"triton": entry(tmp_path, two)})
    by_id = {entity["@id"]: entity for entity in entities}
    assert by_id["#prebuilt-triton"]["datasetLicenses"] == two
    assert by_id["#prebuilt-triton"]["prebuiltContents"] == ["surface_products"]
    assert action_records["triton"]["hhemt:prebuiltModel"] == {"@id": "#prebuilt-triton"}
    assert "#prebuilt-swmm" not in by_id and "hhemt:prebuiltModel" not in action_records["swmm"]
    assert str(tmp_path) not in str(entities)


def test_an_analysis_with_no_entry_adds_no_prebuilt_entity():
    action_records, entities = records({})
    assert not any(entity["@id"].startswith("#prebuilt-") for entity in entities)
    assert all("hhemt:prebuiltModel" not in record for record in action_records.values())


# --- the publish finding (DR-15) -------------------------------------------------------------------------------


def test_every_unknown_dataset_license_is_one_finding_and_a_known_one_is_none(tmp_path):
    entries = {
        "triton": entry(
            tmp_path,
            [
                {"dataset": "terrain", "license": "unknown"},
                {"dataset": "roughness", "license": "CC0-1.0"},
                {"dataset": "buildings", "license": "unknown"},
            ],
        )
    }
    findings = publishing.unknown_prebuilt_dataset_license_findings(
        SimpleNamespace(cfg_analysis=SimpleNamespace(prebuilt_model_directories=entries))
    )
    assert len(findings) == 2
    assert "terrain" in findings[0] and "buildings" in findings[1]
    assert not publishing.unknown_prebuilt_dataset_license_findings(SimpleNamespace(cfg_analysis=SimpleNamespace()))


# --- the bundle path policy of the nested path -----------------------------------------------------------------

NESTED = "prebuilt_model_directories.{*}.path"


def test_the_nested_path_has_a_policy_row_and_is_enumerated():
    assert NESTED in enumerate_path_fields(analysis_config)
    assert NESTED in _PATH_FIELD_POLICY


def test_a_mapping_fan_out_reads_and_writes_the_values_in_order_without_changing_the_input():
    cfg = {"prebuilt_model_directories": {"a": {"path": "/x", "dataset_licenses": []}, "b": {"path": "/y"}}}
    assert get_path_field(cfg, NESTED) == ["/x", "/y"]
    out = dict(cfg)
    put_path_field(out, NESTED, ["rel/x", "rel/y"])
    assert get_path_field(out, NESTED) == ["rel/x", "rel/y"]
    assert out["prebuilt_model_directories"]["a"]["dataset_licenses"] == []
    assert get_path_field(cfg, NESTED) == ["/x", "/y"]


def test_an_absent_or_empty_map_reads_as_no_paths_and_writes_nothing():
    assert get_path_field({}, NESTED) == []
    out = {"prebuilt_model_directories": {}}
    put_path_field(out, NESTED, [])
    assert out == {"prebuilt_model_directories": {}}


# --- the finding reaches publish_analysis's result (DR-15) -----------------------------------------------------


class _StubTarget:
    """A deposit target that records nothing and returns the dict a real target returns."""

    def publish(self, **_kwargs):
        return {"target": "zenodo", "data_doi": None}


def _publish(monkeypatch, tmp_path, entries):
    monkeypatch.setattr(publishing, "_sidecar_declares_license", lambda _dir: True)
    monkeypatch.setattr(publishing, "_read_license_from_sidecar", lambda _dir: "CC-BY-4.0")
    monkeypatch.setattr(publishing, "_deposit_set", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        publishing,
        "validate_deposit_size",
        lambda *_args, **_kwargs: {"fits": True, "total_bytes": 0, "limit_bytes": 0},
    )
    monkeypatch.setattr(publishing, "_TARGETS", {"zenodo": _StubTarget})
    analysis = SimpleNamespace(
        analysis_paths=SimpleNamespace(analysis_dir=tmp_path),
        cfg_analysis=SimpleNamespace(dataset_license="CC-BY-4.0", prebuilt_model_directories=entries),
    )
    return publishing.publish_analysis(analysis, target="zenodo")


def test_publish_analysis_lists_each_unknown_dataset_license_in_its_result_and_refuses_nothing(monkeypatch, tmp_path):
    entries = {
        "triton": entry(
            tmp_path,
            [{"dataset": "terrain", "license": "unknown"}, {"dataset": "roughness", "license": "CC0-1.0"}],
        )
    }
    result = _publish(monkeypatch, tmp_path, entries)
    assert result["target"] == "zenodo"
    assert len(result["findings"]) == 1 and "terrain" in result["findings"][0]


def test_publish_analysis_reports_no_finding_without_an_unknown_license(monkeypatch, tmp_path):
    assert _publish(monkeypatch, tmp_path, {})["findings"] == []
