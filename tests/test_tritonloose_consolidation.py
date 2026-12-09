"""AC-C-1 (chunk C1): the loose export, processing and CF rows, and the hydrology skip (DR-6, DR-9, G24).

No solver is compiled or run: every check reads a table, a registry declaration or a stand-in analysis. The
simulation-bearing check (a four-key analysis that consolidates into ``/triton_loose/surface/summary``) runs where the
venue permits it; this file holds the parts that need no solver.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt import cf_conventions
from hhemt.adapters import _triton_family, registry
from hhemt.paths import ScenarioPaths
from hhemt.process_simulation import TRITONSWMM_sim_post_processing
from hhemt.processing_analysis import (
    _PERFORMANCE_MODES,
    _SURFACE_TRITON_FAMILIES,
)
from hhemt.processing_analysis import (
    TRITONSWMM_analysis_post_processing as ProcessingAnalysis,
)

BASE = ("triton", "tritonswmm", "swmm")


# --- the tables hold the loose rows and still hold today's triton_only rows exactly ------------------------------


def test_the_triton_only_rows_are_the_literals_the_generator_replaced():
    p = ProcessingAnalysis
    assert p._MODE_CONFIG["triton_only"] == ("output_triton_only_summary", ["x", "y"])
    assert p._MODE_CONFIG["triton_only_performance"] == ("output_triton_only_performance_summary", None)
    assert p._MODE_TO_TREE_PATH["triton_only"] == "triton_only/surface/summary"
    assert p._MODE_TO_TREE_PATH["triton_only_performance"] == "triton_only/performance/summary"
    assert p._MODE_STEM["triton_only"] == "TRITON_only_summary"
    assert p._MODE_STEM["triton_only_performance"] == "TRITON_only_perf_summary"
    assert p._TIMESERIES_MODE_CONFIG["triton_only_triton_ts"] == "output_triton_only_timeseries"
    assert p._TIMESERIES_MODE_CONFIG["triton_only_performance_ts"] == "output_triton_only_performance_timeseries"
    assert p._TIMESERIES_MODE_CONFIG["triton_only_observation_ts"] == "output_triton_only_timeseries"
    assert p._TIMESERIES_MODE_TO_TREE_PATH["triton_only_triton_ts"] == "triton_only/surface/timeseries"
    assert p._TIMESERIES_MODE_TO_TREE_PATH["triton_only_performance_ts"] == "triton_only/performance/timeseries"
    assert p._TIMESERIES_MODE_TO_TREE_PATH["triton_only_observation_ts"] == "triton_only/triton_observation/timeseries"
    assert {
        p._TIMESERIES_MODE_MODEL[f"triton_only_{s}"] for s in ("triton_ts", "performance_ts", "observation_ts")
    } == {"triton"}
    assert p._TIMESERIES_CLEARED_FIELDS["triton_only_triton_ts"] == (
        "consolidated_triton_timeseries_cleared",
        "consolidated_triton_timeseries_clearing_pending",
    )
    assert p._TIMESERIES_CLEARED_FIELDS["triton_only_performance_ts"] == (
        "consolidated_performance_timeseries_cleared",
        "consolidated_performance_timeseries_clearing_pending",
    )
    assert p._TIMESERIES_CLEARED_FIELDS["triton_only_observation_ts"] == (
        "consolidated_observation_timeseries_cleared",
        "consolidated_observation_timeseries_clearing_pending",
    )
    assert p._PERFORMANCE_BY_RANK_GROUPS["triton_only_performance"] == (
        "triton_only/performance/summary_by_rank",
        "output_triton_only_performance_summary",
        "output_triton_only_performance_timeseries",
    )
    assert "triton_only_observation_ts" in p._OBSERVATION_SERIES_MODES


def test_the_loose_rows_name_the_loose_stores_and_the_triton_loose_tree_family():
    p = ProcessingAnalysis
    assert p._MODE_CONFIG["triton_loose"] == ("output_tritonloose_summary", ["x", "y"])
    assert p._MODE_CONFIG["triton_loose_performance"] == ("output_tritonloose_performance_summary", None)
    assert p._MODE_TO_TREE_PATH["triton_loose"] == "triton_loose/surface/summary"
    assert p._MODE_TO_TREE_PATH["triton_loose_performance"] == "triton_loose/performance/summary"
    assert p._MODE_STEM["triton_loose"] == "TRITON_loose_summary"
    assert p._MODE_STEM["triton_loose_performance"] == "TRITON_loose_perf_summary"
    assert p._TIMESERIES_MODE_CONFIG["triton_loose_triton_ts"] == "output_tritonloose_timeseries"
    assert p._TIMESERIES_MODE_TO_TREE_PATH["triton_loose_triton_ts"] == "triton_loose/surface/timeseries"
    assert (
        p._TIMESERIES_MODE_TO_TREE_PATH["triton_loose_observation_ts"] == "triton_loose/triton_observation/timeseries"
    )
    assert {
        p._TIMESERIES_MODE_MODEL[f"triton_loose_{s}"] for s in ("triton_ts", "performance_ts", "observation_ts")
    } == {"tritonloose"}
    assert p._PERFORMANCE_BY_RANK_GROUPS["triton_loose_performance"][0] == "triton_loose/performance/summary_by_rank"
    assert "triton_loose_observation_ts" in p._OBSERVATION_SERIES_MODES
    assert "triton_loose_performance" in _PERFORMANCE_MODES


def test_every_mode_table_names_the_same_loose_modes():
    p = ProcessingAnalysis
    summary_modes = {m for m in p._MODE_TO_TREE_PATH if m.startswith("triton_loose")}
    assert summary_modes == {m for m in p._MODE_CONFIG if m.startswith("triton_loose")}
    assert summary_modes == {m for m in p._MODE_STEM if m.startswith("triton_loose")}
    series_modes = {m for m in p._TIMESERIES_MODE_CONFIG if m.startswith("triton_loose")}
    assert len(series_modes) == 3
    for table in (p._TIMESERIES_MODE_TO_TREE_PATH, p._TIMESERIES_MODE_MODEL, p._TIMESERIES_CLEARED_FIELDS):
        assert {m for m in table if m.startswith("triton_loose")} == series_modes


@pytest.mark.parametrize("family", _SURFACE_TRITON_FAMILIES, ids=lambda f: f["mode"])
def test_the_generator_rows_agree_with_the_registered_family_records(family):
    """The helper's names are the ``TritonFamily`` record's, so a record edit that leaves the table behind fails."""
    record = _triton_family.family_for(family["key"])
    assert record.mode == family["mode"]
    assert record.summary_attr == family["summary"]
    assert record.performance_summary_attr == family["performance_summary"]
    assert record.series_attr == family["series"]
    assert record.performance_attr == family["performance_series"]
    assert registry.family_for(family["key"]) == family["tree"]
    assert f"{family['stem']}_summary" in record.summary_stems
    assert f"{family['stem']}_perf_summary" in record.summary_stems
    fields = {f.name for f in dataclasses.fields(ScenarioPaths)}
    for attr in (family["summary"], family["performance_summary"], family["series"], family["performance_series"]):
        assert attr in fields, attr


# --- _mode_model: the family whose mode is a prefix ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "model"),
    [
        ("triton_loose", "tritonloose"),
        ("triton_loose_performance", "tritonloose"),
        ("triton_loose_triton_ts", "tritonloose"),
        ("triton_loose_observation_ts", "tritonloose"),
        ("triton_only", "triton"),
        ("triton_only_performance", "triton"),
        ("triton_only_triton_ts", "triton"),
        ("tritonswmm_triton", "tritonswmm"),
        ("tritonswmm_performance", "tritonswmm"),
        ("swmm_only_node", "swmm"),
        ("swmm_only_system", "swmm"),
    ],
)
def test_mode_model_returns_the_key_of_the_family_that_wrote_the_store(mode, model):
    assert ProcessingAnalysis._mode_model(mode) == model


def test_every_mode_of_every_table_resolves_to_an_enabled_adapter_key():
    p = ProcessingAnalysis
    for mode in (*p._MODE_CONFIG, *p._TIMESERIES_MODE_CONFIG):
        assert ProcessingAnalysis._mode_model(mode) in registry.ADAPTER_MODULES, mode


# --- the loose export and processing methods ------------------------------------------------------------------------


def test_the_loose_family_names_methods_the_post_processor_has():
    record = _triton_family.family_for("tritonloose")
    for name in (record.export_method, record.performance_method, record.performance_summary_method):
        assert callable(getattr(TRITONSWMM_sim_post_processing, name, None)), name
    reader = registry.descriptor("tritonloose").performance_summary_reader
    assert isinstance(getattr(TRITONSWMM_sim_post_processing, reader, None), property), reader
    # triton's own names stay the methods its record names.
    triton = _triton_family.family_for("triton")
    assert triton.export_method == "_export_TRITON_only_outputs"
    assert callable(getattr(TRITONSWMM_sim_post_processing, triton.export_method))


def test_the_thin_loose_methods_hand_the_loose_key_to_the_shared_body(monkeypatch):
    seen: list[tuple[str, str, dict]] = []
    for shared in (
        "_export_triton_surface_outputs",
        "_export_triton_surface_performance_tseries",
        "_export_triton_surface_performance_summary",
    ):
        monkeypatch.setattr(
            TRITONSWMM_sim_post_processing,
            shared,
            lambda self, key, _name=shared, **kwargs: seen.append((_name, key, kwargs)),
        )
    proc = object.__new__(TRITONSWMM_sim_post_processing)

    proc._export_TRITON_loose_outputs(verbose=False)
    proc._export_TRITON_loose_performance_tseries()
    proc._export_TRITON_loose_performance_summary()
    proc._export_TRITON_only_outputs(verbose=False)

    assert [(name, key) for name, key, _ in seen] == [
        ("_export_triton_surface_outputs", "tritonloose"),
        ("_export_triton_surface_performance_tseries", "tritonloose"),
        ("_export_triton_surface_performance_summary", "tritonloose"),
        ("_export_triton_surface_outputs", "triton"),
    ]


def test_the_shared_export_refuses_by_the_record_when_the_raw_directory_is_not_set(tmp_path):
    proc = object.__new__(TRITONSWMM_sim_post_processing)
    proc.scen_paths = SimpleNamespace(
        output_tritonloose_timeseries=tmp_path / "TRITON_loose_tseries.zarr", out_tritonloose=None
    )
    proc._scenario = SimpleNamespace(scen_paths=proc.scen_paths)
    proc._resolve_clear_raw = lambda override: ()
    proc._consolidated_timeseries_cleared = lambda kind: False
    proc._already_written = lambda path: False
    proc._validate_path = lambda path, name: path
    proc._analysis = SimpleNamespace(cfg_analysis=SimpleNamespace(TRITON_raw_output_type="bin"))
    proc.log = SimpleNamespace(TRITON_timeseries_written=None)

    with pytest.raises(FileNotFoundError, match="out_tritonloose path is None"):
        TRITONSWMM_sim_post_processing._export_triton_surface_outputs.__wrapped__(proc, "tritonloose")


# --- CF modes and the cleared-copy messages ------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", ["performance", "performance_by_rank", "performance_tseries"])
def test_the_loose_cf_modes_carry_the_triton_only_entries(suffix):
    table = cf_conventions._CF_VARIABLE_OVERRIDES_BY_MODE
    assert table[f"triton_loose_{suffix}"] == table[f"triton_only_{suffix}"]
    assert table[f"triton_loose_{suffix}"]


def test_the_loose_performance_summary_carries_the_performance_provenance():
    assert "triton_loose_performance" in cf_conventions._PERF_SUMMARY_PROVENANCE_MODES
    assert (
        cf_conventions._QUANTITY_PROVENANCE_BY_MODE["triton_loose_performance"]
        == (cf_conventions._QUANTITY_PROVENANCE_BY_MODE["triton_only_performance"])
    )


def test_the_cleared_copy_messages_name_the_triton_loose_branch():
    from hhemt.analysis_validation import _RECLAIM_LOG_FIELDS

    assert "triton_loose/surface/timeseries" in _RECLAIM_LOG_FIELDS["consolidated_triton_timeseries_cleared"]
    assert "triton_only/surface/timeseries" in _RECLAIM_LOG_FIELDS["consolidated_triton_timeseries_cleared"]
    assert "triton_loose/performance/timeseries" in _RECLAIM_LOG_FIELDS["consolidated_performance_timeseries_cleared"]


# --- G24: no hydrology consolidation when no hydrology run happens -------------------------------------------------


def _processing(tmp_path, enabled, *, hydrology=True):
    store = tmp_path / "analysis_datatree.zarr"
    analysis = SimpleNamespace(
        _system=SimpleNamespace(cfg_system=SimpleNamespace(toggle_use_swmm_for_hydrology=hydrology)),
        _get_enabled_model_types=lambda: list(enabled),
        analysis_paths=SimpleNamespace(analysis_datatree_zarr=store),
        cfg_analysis=SimpleNamespace(
            toggle_consolidate_timeseries=True, toggle_clear_scenario_timeseries_after_consolidation=False
        ),
    )
    processing = object.__new__(ProcessingAnalysis)
    processing._analysis = analysis
    return processing, store


@pytest.mark.parametrize(
    ("enabled", "hydrology", "expected"),
    [
        (("triton", "tritonswmm", "swmm"), True, "tritonswmm"),
        (("triton", "swmm"), True, "triton_only"),
        (("triton", "tritonloose"), True, "triton_only"),
        (("tritonswmm", "tritonloose"), True, "tritonswmm"),
        (("triton", "tritonswmm", "swmm", "tritonloose"), True, "tritonswmm"),
        (("swmm",), True, None),
        (("tritonloose",), True, None),
        (("swmm", "tritonloose"), True, None),
        (("triton",), False, None),
    ],
)
def test_the_hydrology_family_exists_only_when_a_hydrology_run_happens(tmp_path, enabled, hydrology, expected):
    processing, _ = _processing(tmp_path, enabled, hydrology=hydrology)
    assert processing._hydrology_family() == expected


@pytest.mark.parametrize("enabled", [("swmm",), ("tritonloose",), ("swmm", "tritonloose")])
def test_consolidating_hydrology_for_an_analysis_with_no_hydrology_run_does_not_raise(tmp_path, enabled):
    """swmm-only and loose-only analyses, toggle True, timeseries consolidation on: no capture exists, none is read."""
    processing, store = _processing(tmp_path, enabled)
    assert processing._analysis.cfg_analysis.toggle_consolidate_timeseries is True
    processing._analysis.df_sims = SimpleNamespace(index=[0, 1])

    assert processing.consolidate_hydrology() == store
    assert not Path(store).exists(), "a hydrology group was written for an analysis with no hydrology run"


def test_an_analysis_with_a_hydrology_run_still_reaches_the_hydrology_consolidation(tmp_path):
    """The control: with a hydrology run the family exists, so the consolidation goes on to read its scenarios."""
    processing, _ = _processing(tmp_path, ("triton", "tritonloose"))
    processing._analysis.df_sims = SimpleNamespace(index=[])
    processing._event_removed_and_in_tree = lambda *args, **kwargs: False
    reached: list[str] = []
    processing._hydrology_groups = lambda family: reached.append(family) or ("a", "b", "c")

    try:
        processing.consolidate_hydrology()
    except Exception:  # whatever the stand-in lacks after the family is chosen is not what this test asks about
        pass

    assert reached == ["triton_only"]
