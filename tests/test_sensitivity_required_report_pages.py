"""A sensitivity workflow refuses, at run entry, a reporting set that lacks the pages its master always builds.

The master's ``rule all`` enumerates seven common pages whichever set is active, so a set that carries none of them
(``model_selection`` alone) fails much later, at the Snakemake dry run, with a missing-input error. The master
generators and the preflight read one definition (``master_required_builder_keys`` and
``master_common_page_targets``); the composed pair ``[sensitivity, model_selection]`` of the documented procedure
passes, and the render-only and bundle paths, which resolve a set without this validator, are unchanged.
"""

from __future__ import annotations

import pytest

from hhemt.config.report import (
    ModelSelectionConfig,
    report_config,
    resolve_active_reporting_set,
    validate_active_reporting_set,
)
from hhemt.exceptions import ConfigurationError
from hhemt.report_renderers._reporting_sets import (
    REPORTING_SETS,
    master_common_page_targets,
    master_required_builder_keys,
    set_carries,
)

_SEVEN = (
    "system_overview",
    "per_analysis_summary",
    "scenario_status_appendix",
    "errors_and_warnings",
    "disk_utilization",
    "metadata",
    "workflow_performance",
)
_EXT = {key: ".png" if key == "system_overview" else ".html" for key in _SEVEN}


def _cfg(sets, **extra):
    return report_config(
        reporting_set=sets, model_selection=ModelSelectionConfig(base_adapter_key="triton", base_member_id="a"), **extra
    )


def _validate(sets, **extra):
    return validate_active_reporting_set(_cfg(sets, **extra), is_sensitivity=True, sensitivity_csv_path=None)


def test_a_standalone_model_selection_is_refused_naming_every_missing_page_and_the_composition():
    with pytest.raises(ConfigurationError) as raised:
        _validate("model_selection")

    message = str(raised.value)
    assert all(key in message for key in _SEVEN)
    assert "[sensitivity, model_selection]" in message


def test_the_documented_pair_passes_and_carries_every_page_the_master_builds():
    composed = _validate(["sensitivity", "model_selection"])

    assert all(set_carries(composed, key) for key in master_required_builder_keys())
    assert set_carries(composed, "model_selection")


def test_a_disabled_page_is_dropped_from_the_pair_and_from_the_master_targets_and_is_not_required_of_it():
    composed = _validate(["sensitivity", "model_selection"], disabled_renderers=["metadata"])

    assert set_carries(composed, "metadata")
    assert not any("plots/metadata" in target for target in master_common_page_targets(_EXT, ["metadata"]))
    assert len(master_common_page_targets(_EXT, ["metadata"])) == len(_SEVEN) - 1


def test_disabling_a_page_a_set_does_not_carry_cannot_lift_the_refusal():
    """The unknown-key check at run entry names the key first, so disabling never hides a missing page."""
    with pytest.raises(ConfigurationError) as raised:
        _validate("model_selection", disabled_renderers=["system_overview"])

    assert "disabled_renderers" in str(raised.value)


def test_every_registered_sensitivity_set_other_than_model_selection_carries_the_required_pages():
    sensitivity_sets = {name: s for name, s in REPORTING_SETS.items() if s.shape == "sensitivity"}

    assert "model_selection" in sensitivity_sets and len(sensitivity_sets) > 1
    for name, reporting_set in sensitivity_sets.items():
        carried = all(set_carries(reporting_set, key) for key in master_required_builder_keys())
        assert carried == (name != "model_selection"), name


def test_the_render_only_path_resolves_a_standalone_model_selection_without_the_run_entry_refusal():
    resolved = resolve_active_reporting_set(_cfg("model_selection"), is_sensitivity=True)

    assert resolved.name == "model_selection"


def test_the_master_targets_are_the_page_templates_paths_with_the_extension_applied_in_emitted_order():
    assert master_required_builder_keys() == _SEVEN
    assert master_common_page_targets(_EXT, []) == [
        "plots/system_overview.png",
        "plots/per_analysis/summary_table.html",
        "plots/appendix/scenario_status.html",
        "plots/errors_and_warnings/validation_report.html",
        "plots/disk_utilization.html",
        "plots/metadata.html",
        "plots/workflow_performance.html",
    ]
