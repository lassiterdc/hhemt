"""DR-13 / AC-L3-1: emitted solver declarations, routes and binary fingerprints."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from hhemt import provenance
from hhemt.adapters import registry
from hhemt.adapters.license import NOT_LEGAL_ADVICE, LicenseDeclaration, ProgramLicense


class _Field:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.setattr(provenance, "_toolkit_git_sha", lambda: "deadbeef")
    monkeypatch.setattr(provenance, "_output_ids", lambda *args: [])
    return SimpleNamespace(
        cfg_analysis=SimpleNamespace(analysis_id="license-test", dataset_license="CC0-1.0"),
        cfg_hpc_system=None,
        _get_enabled_model_types=lambda: ["triton", "swmm"],
        df_sims=SimpleNamespace(index=[0, 1]),
        log=SimpleNamespace(
            workflow_submission_time=_Field("2026-12-01T00:00:00"),
            workflow_submission_node=_Field("license-test-node"),
        ),
        _case_manifest=SimpleNamespace(case_name="license-test", description="", manifest={}),
    )


def _emit(analysis, **kwargs):
    return provenance.emit_provenance(analysis, code_repository="https://example.org/hhemt", **kwargs)


def _graph(sidecar):
    return {entity["@id"]: entity for entity in json.loads(sidecar)["@graph"]}


@pytest.mark.parametrize("container, route", [(None, "build_from_source"), (object(), "container_image")])
def test_each_action_references_one_complete_adapter_declaration(analysis, container, route):
    analysis.cfg_hpc_system = SimpleNamespace(container=container)
    first = _emit(analysis)
    assert first == _emit(analysis), "Both core and sidecar must remain byte-deterministic"
    graph = _graph(first[1])
    assert {key for key in graph if key.startswith("#license-")} == {"#license-triton", "#license-swmm"}
    actions = [entity for entity in graph.values() if entity.get("@type") == "CreateAction"]
    assert len(actions) == 4
    for key in ("triton", "swmm"):
        declaration = registry.get(key).declare().license_declaration
        entity = graph[f"#license-{key}"]
        assert entity["@type"] == "CreativeWork"
        assert entity["disambiguatingDescription"] == NOT_LEGAL_ADVICE
        assert entity["programs"] == [
            {
                "program": p.program,
                "terms_name": p.terms_name,
                "terms_version": p.terms_version,
                "date_read": p.date_read,
                "status": p.status,
                "permitted_routes": sorted(p.permitted_routes),
                "acceptance_required": p.acceptance_required,
                "conditions": list(p.conditions),
                "spdx": p.spdx,
            }
            for p in declaration.programs
        ]
        for action in (a for a in actions if a["@id"].endswith(f"-{key}")):
            assert action["license"] == {"@id": f"#license-{key}"}
            assert action["hhemt:route"] == route
            assert "hhemt:binarySha256" not in action


def test_user_binary_digest_and_full_declaration_are_recorded(analysis, monkeypatch, tmp_path):
    binary = tmp_path / "solver"
    content = b"solver bytes\x00\xff" * 100_000  # Cross the streaming chunk boundary.
    binary.write_bytes(content)
    declaration = LicenseDeclaration(
        programs=(
            ProgramLicense(
                program="test solver",
                terms_name="test terms",
                terms_version="test-1",
                date_read="2026-12-01",
                status="cleared",
                permitted_routes=frozenset({"user_supplied_binary"}),
                acceptance_required=False,
                conditions=("Keep this exact quotation.\nIncluding its newline.",),
                spdx="MIT",
            ),
        )
    )
    original_get = registry.get
    monkeypatch.setattr(
        registry,
        "get",
        lambda key: (
            SimpleNamespace(declare=lambda: SimpleNamespace(license_declaration=declaration))
            if key == "test-binary"
            else original_get(key)
        ),
    )
    analysis._get_enabled_model_types = lambda: ["test-binary", "swmm"]
    first = _emit(analysis, user_supplied_binaries={"test-binary": binary})
    assert first == _emit(analysis, user_supplied_binaries={"test-binary": binary})
    graph = _graph(first[1])
    assert graph["#license-test-binary"]["programs"] == [
        {
            "program": "test solver",
            "terms_name": "test terms",
            "terms_version": "test-1",
            "date_read": "2026-12-01",
            "status": "cleared",
            "permitted_routes": ["user_supplied_binary"],
            "acceptance_required": False,
            "conditions": ["Keep this exact quotation.\nIncluding its newline."],
            "spdx": "MIT",
        }
    ]
    for event in (0, 1):
        action = graph[f"#run--{event}-test-binary"]
        assert action["license"] == {"@id": "#license-test-binary"}
        assert action["hhemt:route"] == "user_supplied_binary"
        assert action["hhemt:binarySha256"] == hashlib.sha256(content).hexdigest()
        assert "hhemt:binarySha256" not in graph[f"#run--{event}-swmm"]
    assert str(binary) not in first[1]


def test_master_without_run_units_still_records_enabled_declarations(analysis):
    graph = _graph(_emit(analysis, with_run_units=False)[1])
    assert "#license-triton" in graph and "#license-swmm" in graph
    assert not any(entity.get("@type") == "CreateAction" for entity in graph.values())
