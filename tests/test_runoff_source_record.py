"""AC-C4-1 (DR-10): the runoff source is recorded in the consolidated store and the RO-Crate, and a report labels a
comparison across runoff sources a hydrology difference. No solver is run; every stand-in is duck-typed."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from hhemt import provenance
from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing
from hhemt.report_renderers._hydrology_panel import runoff_source_comparison_label
from tests.test_consolidation_store_preservation import _gate_analysis


class _Field:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


def _post_processing(tmp_path, **cfg_fields):
    analysis = _gate_analysis(tmp_path, [0], None)
    analysis.cfg_analysis = SimpleNamespace(analysis_id="record", toggle_consolidate_timeseries=False, **cfg_fields)
    return TRITONSWMM_analysis_post_processing(analysis)


@pytest.mark.parametrize("selected", ["swmm_hydrographs", "rain_on_grid"])
def test_the_consolidated_store_root_carries_the_runoff_source(tmp_path, selected):
    pp = _post_processing(tmp_path, runoff_source=selected)
    assert pp._consolidated_root_attrs("fp")["runoff_source"] == selected


def test_a_config_stating_no_selection_is_recorded_as_the_default(tmp_path):
    pp = _post_processing(tmp_path)
    assert pp._consolidated_root_attrs("fp")["runoff_source"] == "swmm_hydrographs"


def test_changing_the_runoff_source_invalidates_the_stamped_store_and_the_default_keeps_its_fingerprint(tmp_path):
    default = _post_processing(tmp_path)._consolidation_inputs_fingerprint()
    explicit_default = _post_processing(tmp_path, runoff_source="swmm_hydrographs")._consolidation_inputs_fingerprint()
    rain_on_grid = _post_processing(tmp_path, runoff_source="rain_on_grid")._consolidation_inputs_fingerprint()
    assert explicit_default == default
    assert rain_on_grid != default


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.setattr(provenance, "_toolkit_git_sha", lambda: "deadbeef")
    monkeypatch.setattr(provenance, "_output_ids", lambda *args: [])
    return SimpleNamespace(
        cfg_analysis=SimpleNamespace(analysis_id="record", dataset_license="CC0-1.0", runoff_source="rain_on_grid"),
        cfg_hpc_system=None,
        _get_enabled_model_types=lambda: ["triton"],
        df_sims=SimpleNamespace(index=[0, 1]),
        log=SimpleNamespace(
            workflow_submission_time=_Field("2026-12-01T00:00:00"),
            workflow_submission_node=_Field("record-node"),
        ),
        _case_manifest=SimpleNamespace(case_name="record", description="", manifest={}),
    )


def _run_entities(analysis):
    sidecar = provenance.emit_provenance(analysis, code_repository="https://example.org/hhemt")[1]
    return [e for e in json.loads(sidecar)["@graph"] if e.get("@type") == "CreateAction"]


def test_every_run_entity_of_the_crate_carries_the_runoff_source(analysis):
    entities = _run_entities(analysis)
    assert len(entities) == 2
    assert {e["hhemt:runoffSource"] for e in entities} == {"rain_on_grid"}


def test_the_crate_records_the_default_for_a_config_stating_no_selection(analysis):
    del analysis.cfg_analysis.runoff_source
    assert {e["hhemt:runoffSource"] for e in _run_entities(analysis)} == {"swmm_hydrographs"}


def test_runs_of_different_runoff_sources_are_labelled_a_hydrology_difference():
    label = runoff_source_comparison_label(["swmm_hydrographs", "rain_on_grid", "swmm_hydrographs"])
    assert label.startswith("Hydrology difference")
    assert "rain_on_grid" in label and "swmm_hydrographs" in label


@pytest.mark.parametrize("sources", [[], ["rain_on_grid"], ["swmm_hydrographs", "swmm_hydrographs"]])
def test_runs_sharing_a_runoff_source_are_not_labelled(sources):
    assert runoff_source_comparison_label(sources) == ""


def _selection_stand_ins(sources: dict[str, str]):
    pairs = [SimpleNamespace(member_id=member, status="head") for member in sources] + [
        SimpleNamespace(member_id="skipped", status="shared")
    ]
    members = {m: SimpleNamespace(cfg_analysis=SimpleNamespace(runoff_source=s)) for m, s in sources.items()}
    members["skipped"] = SimpleNamespace(cfg_analysis=SimpleNamespace(runoff_source="rain_on_grid"))
    return SimpleNamespace(pairs=pairs), members


def test_the_model_selection_report_labels_a_comparison_across_runoff_sources():
    from hhemt.report_renderers.model_selection import hydrology_difference_label

    table, members = _selection_stand_ins({"0": "swmm_hydrographs", "1": "rain_on_grid"})
    label = hydrology_difference_label(table, members, SimpleNamespace(head="0"))
    assert label.startswith("Hydrology difference")


def test_the_model_selection_report_leaves_a_same_source_comparison_unlabelled_and_ignores_unrun_pairs():
    from hhemt.report_renderers.model_selection import hydrology_difference_label

    table, members = _selection_stand_ins({"0": "swmm_hydrographs", "1": "swmm_hydrographs"})
    assert hydrology_difference_label(table, members, SimpleNamespace(head="0")) == ""
