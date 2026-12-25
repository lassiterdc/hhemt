"""Reviewer instruments for chunk 3b.5 (G28, the adapter declarations for the T7 residue).

Local-workstation-safe: descriptor reads, stand-in call arguments and string checks; no solver, no compilation. Each
test states the BASE behaviour of a converted site as a literal and asks the declarations to reproduce it, so a
declaration that is wrong or over-broad (a defect trigger that widens a candidate population, a software source
list that moves the refusal text, a status key that moves a label) fails here rather than in a later run.
"""

from __future__ import annotations

from itertools import combinations
from types import SimpleNamespace

import pytest

from hhemt.adapters import _swmm_family, _triton_family, base, registry
from hhemt.exceptions import CLIValidationError

BASE_KEYS = ("triton", "tritonswmm", "swmm")


def test_the_three_in_tree_keys_are_still_the_base_keys_in_registration_order():
    assert tuple(k for k in registry.keys() if k in BASE_KEYS) == BASE_KEYS


def test_defect_triggers_reproduce_the_bases_candidate_model_map():
    """Base: resumed_coupled adds tritonswmm; resumed_any and always add both; the ``coupled`` trigger adds NONE.

    ``check_coupled_resume_validity`` builds the resume-candidate population from this map, so a key that also
    declares ``coupled`` widens the examined rows for a defect whose trigger is not about resuming.
    """
    expected = {
        "resumed_coupled": {"tritonswmm"},
        "resumed_any": {"tritonswmm", "triton"},
        "always": {"tritonswmm", "triton"},
        "coupled": set(),
    }
    for trigger, models in expected.items():
        got = {key for key in BASE_KEYS if trigger in registry.descriptor(key).defect_triggers}
        assert got == models, (trigger, got, models)


def test_the_redownload_refusal_text_is_the_bases_byte_for_byte():
    from hhemt.cli import _validate_cli_arguments

    args = dict(
        verbose=False,
        quiet=False,
        overwrite=False,
        override_force_rerun=None,
        which="both",
        model="auto",
        log_level="INFO",
        walltime=None,
    )
    for value in ("none", "triton", "swmm", "all"):
        _validate_cli_arguments(redownload=value, **args)
    with pytest.raises(CLIValidationError) as excinfo:
        _validate_cli_arguments(redownload="tritonswmm", **args)
    text = str(excinfo.value)
    assert "Invalid redownload: tritonswmm" in text
    assert "Must be one of: none, triton, swmm, all" in text


def test_status_keys_are_the_bases_detail_labels():
    assert _triton_family.STATUS_KEY == "triton"
    assert _swmm_family.STATUS_KEY == "swmm"


def test_compile_diagnostics_keep_the_bases_order_labels_and_gpu_paths():
    """Coupled first, then the others in registration order, with the base's labels and GPU build attributes."""
    declared = sorted((registry.descriptor(key) for key in BASE_KEYS), key=lambda d: not d.is_coupled)
    assert [(d.compilation_label, d.compilation_success_attr) for d in declared] == [
        ("TRITON-SWMM", "compilation_successful"),
        ("TRITON-only", "compilation_triton_only_successful"),
        ("SWMM", "compilation_swmm_successful"),
    ]
    gpu = {d.compilation_label: d.gpu_compile_path_attr for d in declared}
    assert gpu == {"TRITON-SWMM": "compilation_logfile_gpu", "TRITON-only": "TRITON_build_dir_gpu", "SWMM": None}


def test_raw_source_and_performance_declarations_match_the_base_paths():
    triton, coupled, swmm = (registry.descriptor(key) for key in BASE_KEYS)
    assert (triton.output_dir, coupled.output_dir, swmm.output_dir) == ("out_triton", "out_tritonswmm", "out_swmm")
    assert (swmm.raw_binary_attr, swmm.raw_binary_name) == ("swmm_full_out_file", "full.out")
    assert triton.raw_binary_attr is None and coupled.raw_binary_attr is None
    assert {key for key in BASE_KEYS if registry.descriptor(key).performance_summary_path} == {"triton", "tritonswmm"}
    assert coupled.performance_summary_mode == "tritonswmm_performance"
    assert triton.performance_summary_mode == "triton_only_performance"
    assert coupled.performance_summary_reader == "TRITONSWMM_performance_summary"
    assert triton.performance_summary_reader == "TRITON_only_performance_summary"
    assert coupled.performance_summary_path == "output_tritonswmm_performance_summary"
    assert triton.performance_summary_path == "output_triton_only_performance_summary"


def test_the_primary_model_choice_over_every_selection_equals_the_bases_chain():
    """Base chain: tritonswmm if selected, else triton, else swmm. The descriptor key must give the same answer."""

    def declared(key):
        descriptor = registry.descriptor(key)
        return (not descriptor.is_coupled, not descriptor.accepts_input(base.ScenarioInput.SURFACE_PRODUCTS))

    for size in (1, 2, 3):
        for subset in combinations(BASE_KEYS, size):
            chosen = min(subset, key=declared)
            expected = "tritonswmm" if "tritonswmm" in subset else "triton" if "triton" in subset else "swmm"
            assert chosen == expected, (subset, chosen, expected)


def test_every_in_tree_adapter_and_the_double_declare_every_field_the_core_now_reads():
    """An adapter missing a declaration the core reads would fail at a call site; check them at the descriptor."""
    from tests.adapter_double import double_adapter

    descriptors = {key: registry.descriptor(key) for key in BASE_KEYS}
    descriptors[double_adapter.DOUBLE_KEY] = double_adapter.DoubleAdapter().declare()
    for key, declared in descriptors.items():
        assert callable(declared.resource_reader), key
        if key in BASE_KEYS:  # the double writes beside its scenario root and declares no output directory
            assert declared.output_dir, key
        triple = (
            declared.performance_summary_path,
            declared.performance_summary_reader,
            declared.performance_summary_mode,
        )
        assert all(v is None for v in triple) or all(v for v in triple), key
        if declared.compilation_success_attr:
            assert declared.compilation_label, key
        # the raw-source gate answers True/False only through one of these two declarations
        assert declared.raw_binary_attr or declared.performance_summary_path, key
        assert declared.resume_schedule_evidence in (None, "coupled_stamp", "count"), key


def test_the_standalone_resource_reader_keeps_the_bases_dict_order_and_values(monkeypatch):
    """Base ``df_status`` row order for a SWMM row: expected resources, then the observed block, in this order."""
    import hhemt.swmm_output_parser as parser

    monkeypatch.setattr(parser, "retrieve_swmm_performance_stats_from_rpt", lambda _rpt: {"actual_omp_threads": 3})
    cfg = SimpleNamespace(n_omp_threads=4)
    analysis = SimpleNamespace(cfg_analysis=cfg)
    scen = SimpleNamespace(scen_paths=SimpleNamespace(swmm_full_rpt_file="x.rpt"))
    row = _swmm_family.resource_evidence(analysis, scen, 0, "swmm")
    assert list(row) == [
        "run_mode",
        "n_mpi_procs",
        "n_omp_threads",
        "n_gpus",
        "backend_used",
        "n_nodes",
        "actual_nTasks",
        "actual_omp_threads",
        "actual_gpus",
        "actual_total_gpus",
        "actual_gpu_backend",
        "actual_distinct_gpus",
        "gpu_binding_verdict",
        "actual_build_type",
        "actual_cpu",
        "actual_gpu",
    ]
    assert row["run_mode"] == "openmp" and row["n_omp_threads"] == 4 and row["actual_omp_threads"] == 3
    assert row["n_nodes"] == 1 and row["actual_nTasks"] == 1 and row["actual_gpu_backend"] == "none"
    assert row["actual_build_type"] == "SWMM"
    cfg.n_omp_threads = 1
    assert _swmm_family.resource_evidence(analysis, scen, 0, "swmm")["run_mode"] == "serial"
