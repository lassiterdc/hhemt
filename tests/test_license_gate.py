"""DR-12 / AC-L2-1: one predicate gates resolution, preflight and run entry."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from hhemt.adapters import registry
from hhemt.adapters.license import LicenseDeclaration, ProgramLicense, StageRef, license_refusals, provision_routes
from hhemt.analysis import TRITONSWMM_analysis
from hhemt.config.hpc_system import ContainerSpec, hpc_system_config
from hhemt.config.system import system_config
from hhemt.exceptions import ConfigurationError
from hhemt.validation import preflight_validate
from tests.adapter_double.double_adapter import DoubleAdapter

KEY = "licenseprobe"


def program(**changes):
    return replace(
        ProgramLicense(
            program="License probe",
            terms_name="Probe terms",
            terms_version="reviewed-v1",
            date_read="2026-12-01",
            status="conditional",
            permitted_routes=frozenset({"build_from_source"}),
            acceptance_required=True,
            conditions=("Retain this notice.",),
        ),
        **changes,
    )


@pytest.fixture
def install(monkeypatch):
    monkeypatch.setattr(registry, "_ADAPTERS", dict(registry._ADAPTERS))
    monkeypatch.setattr(registry, "_DESCRIPTORS", dict(registry._DESCRIPTORS))
    monkeypatch.setattr(registry, "_REGISTRATION_ORDER", list(registry._REGISTRATION_ORDER))

    def register(declaration):
        class Probe(DoubleAdapter):
            def declare(self):
                return replace(super().declare(), key=KEY, license_declaration=declaration)

        adapter = Probe()
        registry.register(adapter)
        return adapter

    return register


@pytest.mark.parametrize("declaration", [None, LicenseDeclaration((program(status="unresolved"),))])
def test_resolution_refuses_missing_or_unresolved_declaration(install, declaration):
    install(declaration)
    with pytest.raises(registry.AdapterLicenseError, match=KEY):
        registry.get(KEY)
    with pytest.raises(registry.AdapterLicenseError, match=KEY):
        registry.get(KEY)


def test_context_free_resolution_does_not_demand_acceptance(install):
    adapter = install(LicenseDeclaration((program(),)))
    assert registry.get(KEY) is adapter


def test_predicate_reports_route_and_exact_adapter_keyed_acceptance(install):
    install(LicenseDeclaration((program(),)))
    descriptor = registry.descriptor(KEY)
    refusals = license_refusals(descriptor, routes={"container_image"}, accepted={})
    assert any("container_image" in refusal for refusal in refusals)
    assert any("reviewed-v1" in refusal for refusal in refusals)
    assert license_refusals(descriptor, routes={"build_from_source"}, accepted={KEY: "reviewed-v1"}) == []
    assert license_refusals(descriptor, accepted={KEY: "stale-v0"})
    assert license_refusals(descriptor, accepted={"License probe": "reviewed-v1"})


def test_every_invoked_program_must_permit_the_route(install):
    second = program(program="Second", permitted_routes=frozenset({"container_image"}))
    install(LicenseDeclaration((program(), second)))
    assert license_refusals(registry.descriptor(KEY), routes={"container_image"})


def test_empty_declaration_is_cleared_in_full_context(install):
    install(LicenseDeclaration())
    assert license_refusals(registry.descriptor(KEY), routes={"container_image"}, accepted={}) == []


def test_route_is_derived_from_container_spec():
    stage = StageRef("solve")
    assert provision_routes(KEY, stage, None, None) == "build_from_source"
    assert provision_routes(KEY, stage, None, SimpleNamespace(container=None)) == "build_from_source"
    cluster = SimpleNamespace(container=ContainerSpec.model_construct())
    assert provision_routes(KEY, stage, None, cluster) == "container_image"


def test_acceptance_defaults_are_not_shared():
    first = system_config.model_construct()
    second = system_config.model_construct()
    first.solver_license_acceptance[KEY] = "reviewed-v1"
    assert second.solver_license_acceptance == {}


def test_preflight_accumulates_license_refusals_beside_other_errors(install, synth_multi_sim_analysis):
    install(LicenseDeclaration((program(),)))
    analysis = synth_multi_sim_analysis
    cfg_analysis = analysis.cfg_analysis.model_copy(update={"adapter_keys": [KEY], "n_mpi_procs": 0})
    cfg_system = analysis._system.cfg_system.model_copy(update={"solver_license_acceptance": {}})
    cfg_hpc = hpc_system_config.model_construct(
        hpc_name="probe", partitions={}, container=ContainerSpec.model_construct()
    )
    result = preflight_validate(cfg_system, cfg_analysis, cfg_hpc_system=cfg_hpc)
    license_errors = [issue for issue in result.errors if issue.field == f"analysis.adapter_keys[{KEY}].license"]
    assert any("container_image" in issue.message for issue in license_errors)
    assert any("reviewed-v1" in issue.message for issue in license_errors)
    assert any(issue not in license_errors for issue in result.errors)


@pytest.mark.parametrize("declaration", [None, LicenseDeclaration((program(status="unresolved"),))])
def test_preflight_accumulates_declaration_refusals(install, synth_multi_sim_analysis, declaration):
    install(declaration)
    analysis = synth_multi_sim_analysis
    cfg_analysis = analysis.cfg_analysis.model_copy(update={"adapter_keys": [KEY]})
    result = preflight_validate(analysis._system.cfg_system, cfg_analysis)
    assert any(issue.field == f"analysis.adapter_keys[{KEY}].license" for issue in result.errors)


def test_run_refuses_same_configuration_before_side_effects(install, tmp_path):
    install(LicenseDeclaration((program(),)))
    # No workflow builder or scenario state: refusal must precede reads of either.
    analysis = object.__new__(TRITONSWMM_analysis)
    analysis._system = SimpleNamespace(cfg_system=SimpleNamespace(solver_license_acceptance={}))
    analysis.cfg_analysis = SimpleNamespace(adapter_keys=[KEY])
    analysis.cfg_hpc_system = hpc_system_config.model_construct(
        hpc_name="probe", partitions={}, container=ContainerSpec.model_construct()
    )
    analysis.analysis_paths = SimpleNamespace(analysis_dir=tmp_path)
    with pytest.raises(ConfigurationError, match=KEY) as raised:
        analysis.run()
    assert "container_image" in str(raised.value)
    assert "reviewed-v1" in str(raised.value)
    assert list(tmp_path.iterdir()) == []
