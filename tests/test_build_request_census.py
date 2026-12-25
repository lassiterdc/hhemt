"""Fail when a test would run a simulation workflow without requesting the model build.

The problem: a workflow run (``analysis.run()``, ``submit_workflow()``, ``test()``) needs the
solver build to exist, and the workflow's setup rule refuses when it does not. On a machine
that has built once, the build is already in the cache, so a test that forgot to request it
stays green there and fails only on a fresh checkout. Nothing else in the suite reds on that
omission, so this module does.

How it decides, in seven rules.

1. Collection, not execution. A child pytest process collects the whole ``tests/`` tree with
   no permitted compile venue and runs nothing, so no fixture is set up and nothing compiles. The
   child starts without ``PYTEST_ADDOPTS`` and with no ``-m``, ``-k`` or ``--deselect``, and the
   test fails if it reports any deselected item: a deselection narrows the items the child
   records. For each collected item the child reads the function OBJECT (a class method
   included) and ``item.fixturenames``, never ``--setup-plan`` text, which cannot see a class
   method and misparses a node line whose parametrize id contains ``]``.
2. Run-reaching. A node reaches a run when its call graph holds a call to an attribute named in
   ``_RUN_ATTRS`` — ``.run(``, ``.submit_workflow(``, ``.test(``, ``.reprocess(`` or
   ``.submit_reprocess_workflow(`` — whose receiver is not the ``subprocess`` module, or a
   command-line invocation of a command whose callback reaches one: ``invoke(app, [...])`` in
   process, or a child ``hhemt`` or ``python -m hhemt`` call. The call graph is the node's own
   function, the function of every fixture in its closure, and every function or method they
   call that resolves (through the caller's ``__globals__`` or an ``import`` statement inside
   its body) to a file under ``tests/`` or the ``hhemt`` package, each walked once. The walk
   crosses into ``hhemt`` because a run is reached there through entry points named by none of
   the three attributes: ``hhemt run-experiment`` reaches ``tk.run(`` only inside
   ``hhemt.experiment_definition.run_experiment``.
3. Covered. A node is covered when it carries the ``compile_tier`` marker, which
   ``tests/conftest.py::pytest_collection_modifyitems`` derives from ``tritonswmm_cpu_compiled``
   in the fixture closure. That derivation is read, not restated here.
4. Excused. A node is excused when every run-reaching call in its graph passes a literal
   ``dry_run=True`` or ``--dry-run`` or is a CLI call carrying ``--help``; when it carries an
   unconditional ``skip`` marker; or when its node id is in the excuse table below. One real call
   beside dry ones is not excused. A GOLDEN-BACKED node is also excused for its ``reprocess`` and
   ``submit_reprocess_workflow`` sites: its closure holds one of the golden-tree fixtures
   (``tests/fixtures/golden_trees.py``) and no compile fixture, so the tree it re-derives is a committed
   finished tree and no solver build is involved. Its ``run``, ``submit_workflow`` and ``test`` sites stay
   unexcused, because those need the solver the golden does not hold.
5. What fails. A run-reaching node that is neither covered nor excused, and a table entry that is
   STALE (its node no longer collects, no longer reaches a run, or is now covered), so the table
   shrinks with the suite instead of rotting.
6. Tree-emptiness, the rung above the run itself. Every run-reaching node is classified from the
   SOURCE of its own function and of every in-scope function its fixture closure reaches, as
   ``override-isolated`` (a case factory called with a literal ``start_from_scratch=True``, or a
   per-test clone helper), ``cache-backed`` (a factory called with a literal
   ``start_from_scratch=False``, with ``share_scratch_root=True``, with a non-literal
   ``start_from_scratch``, or with no ``start_from_scratch`` argument at all — the builder's
   default reads the shared cache), or ``empty-tree`` (no case factory anywhere in the closure
   supplies a tree; a factory is a ``retrieve_*`` callable defined in the fixtures' case modules,
   because those modules also hold helpers that supply none). The class is read from CALL SITES,
   never from a fixture's name, and a mixed closure takes its highest class. This dimension is
   what a later package converts, so a false
   ``empty-tree`` member costs an edit to a file that already reads the cache: every
   ``empty-tree`` entry therefore carries the fixture names in its closure, so a tree supplied by
   an unrecognized factory is visible as a name rather than silently absent.
7. The counts are a machine artifact, not a printed line. Every rung carries its ``unit`` beside
   its ``count`` and its site list, at ``.pytest_cache/build_request_census.json`` (gitignored)
   or at the path ``$HHEMT_BUILD_REQUEST_CENSUS_ARTIFACT`` names. A count published without its
   unit is not a measurement: the re-derive population is measured in SITES, while the triage it
   pays for is measured in NODES.

Not established: the walk is static. It does not see a run reached by dynamic dispatch
(``getattr(obj, name)()``, a callable passed as an argument), a run reached through a call that
resolves outside ``tests/`` and ``hhemt``, a CLI call whose command name no literal, fixture
value or parametrize value spells out, an argv sliced or rebuilt from another (``argv = argv[:-1]``,
which the walk reads as a binding carrying no flag, so the call is never excused), or a
``compile_tier`` mark applied by hand to a test that does not compile. The tree dimension is
static in the same way: a tree supplied by a call that does not resolve statically, by a factory
in a file this module does not recognize, or one a test builds inline by constructing an analysis
object directly instead of through a case factory, reads as ``empty-tree``. Each such entry carries
its fixture names so the member is reviewable rather than merely unknown; and the direct-construction
shape is dormant rather than hypothetical — five modules in ``tests/`` construct an analysis inline,
but the one of them that reaches a run is cache-backed, so no ``empty-tree`` member has this cause.
A ``--dry-run`` or ``--help`` flag excuses a command-line call only when every binding of the argv
name, every ``return`` or ``yield`` of an argv helper, and every return path of an argv fixture
carries it; a parametrize id supplies one value, so its flags are certain.
"""

from __future__ import annotations

import ast
import builtins
import functools
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
from _pytest.mark.structures import ParameterSet
from _pytest.outcomes import Skipped

from tests.fixtures.golden_trees import __all__ as _GOLDEN_FIXTURE_NAMES

pytestmark = pytest.mark.contract("build-request-census")

_TESTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_DIR.parent

# The attribute names that start a workflow, and the literal arguments that make a call a no-op.
_RUN_ATTRS = frozenset({"reprocess", "run", "submit_reprocess_workflow", "submit_workflow", "test"})
# The subset whose call sites are the re-derive population: they rebuild a processed tree.
_RE_DERIVE_ATTRS = frozenset({"reprocess", "submit_reprocess_workflow"})
# The fixtures that hand a test a committed golden tree, and the marker of a compile fixture in a name.
_GOLDEN_FIXTURES = frozenset(_GOLDEN_FIXTURE_NAMES)
_COMPILE_FIXTURE_MARK = "_compiled"
_DRY_FLAG = "--dry-run"
_HELP_FLAG = "--help"
_FLAGS = frozenset({_DRY_FLAG, _HELP_FLAG})

# Tree-emptiness classes, ASCENDING: a closure holding two of them answers with the last one.
_TREE_EMPTY = "empty-tree"
_TREE_CACHE_BACKED = "cache-backed"
_TREE_OVERRIDE_ISOLATED = "override-isolated"
_TREE_CLASSES = (_TREE_EMPTY, _TREE_CACHE_BACKED, _TREE_OVERRIDE_ISOLATED)
_TREE_RANK = {name: rank for rank, name in enumerate(_TREE_CLASSES)}

# Files whose callables construct or retrieve an analysis tree. A call into one of these is what
# makes a closure "supplies a tree" at all; the class then comes from its own literal arguments.
_CASE_FACTORY_MODULES = frozenset({"test_case_builder.py", "test_case_catalog.py"})
# Those two modules also hold helpers that supply no tree, so the callable's own name must match:
# every factory is named `retrieve_*`, and nothing else in either module is one.
_CASE_FACTORY_PREFIX = "retrieve_"
# Per-test clone helpers: they copy a cached tree into a private root rather than share it.
_CLONE_FACTORY_NAMES = frozenset({"clone_analysis_to_tmp", "prepare_clone_dir", "construct_analysis_from_paths"})

# The machine artifact: gitignored under .pytest_cache/, overridable for a consumer that wants it
# elsewhere. A census run must leave no tracked-tree dirt.
_ARTIFACT_ENV = "HHEMT_BUILD_REQUEST_CENSUS_ARTIFACT"
_ARTIFACT_DEFAULT = _REPO_ROOT / ".pytest_cache" / "build_request_census.json"

_STUBBED = "stubbed"
_REFUSES = "refuses before running"
_DRY_NON_LITERAL = "dry run by a non-literal argument"
_CATEGORIES = frozenset({_STUBBED, _REFUSES, _DRY_NON_LITERAL})

# How many helper returns deep an argv expression is traced before the trace gives up.
_DEPTH_LIMIT = 6


@dataclass(frozen=True)
class _Excuse:
    """One adjudicated group of run-reaching nodes that are neither covered nor auto-excused.

    ``category`` is one of ``_CATEGORIES``; ``quote`` is the source line that shows it, copied
    from the test or fixture file; ``node_ids`` are the full pytest node ids it covers.
    """

    category: str
    source: str  # repo-relative path of the file holding the quoted line
    quote: str
    node_ids: tuple[str, ...]


# EXCUSE TABLE: every uncovered run-reaching node that no literal argument or skip marker
# excuses. Adding a row is the one way a new test may reach a run without the build, so each
# row needs a category and the quoted line that shows it.
_EXCUSES: tuple[_Excuse, ...] = (
    _Excuse(
        _REFUSES,
        "tests/test_cli_01_validation.py",
        'analysis_config.write_text("version: 1\\n")',
        (
            "tests/test_cli_01_validation.py::test_retired_mode_flags_are_refused_as_unknown",
            "tests/test_cli_01_validation.py::test_mode_is_a_closed_choice_refused_at_parse_time",
            "tests/test_cli_01_validation.py::test_removed_event_selection_options_are_refused_as_unknown",
            "tests/test_cli_01_validation.py::test_verbose_and_quiet_mutually_exclusive",
            "tests/test_cli_01_validation.py::test_system_config_is_required",
            "tests/test_cli_01_validation.py::test_analysis_config_is_required",
            "tests/test_cli_01_validation.py::test_invalid_model_value",
            "tests/test_cli_01_validation.py::test_invalid_which_value",
            "tests/test_cli_01_validation.py::test_invalid_redownload_value",
            "tests/test_cli_01_validation.py::test_invalid_log_level_value",
            "tests/test_cli_01_validation.py::test_invalid_walltime_format_missing_leading_zero",
            "tests/test_cli_01_validation.py::test_invalid_walltime_format_wrong_separator",
            "tests/test_cli_01_validation.py::test_valid_walltime_format",
            "tests/test_cli_01_validation.py::test_valid_model_values",
            "tests/test_cli_01_validation.py::test_valid_which_values",
            "tests/test_cli_01_validation.py::test_valid_redownload_values",
            "tests/test_cli_01_validation.py::test_valid_log_level_values",
        ),
    ),
    _Excuse(
        _REFUSES,
        "tests/test_cli_02_exit_codes.py",
        '"/nonexistent/system.yaml",',
        ("tests/test_cli_02_exit_codes.py::test_exit_code_2_configuration_error_nonexistent_file",),
    ),
    _Excuse(
        _REFUSES,
        "tests/test_cli_02_exit_codes.py",
        'analysis_config.write_text("version: 1\\n")',
        (
            "tests/test_cli_02_exit_codes.py::test_exit_code_2_cli_validation_error_mutually_exclusive",
            "tests/test_cli_02_exit_codes.py::test_exit_code_2_cli_validation_error_invalid_enum",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_hecras_launch_patches5.py",
        'monkeypatch.setattr(hhemt.scenario, "TRITONSWMM_scenario", MagicMock(return_value=scenario))',
        (
            "tests/test_hecras_launch_patches5.py::test_a_hecras_adapter_consolidates_without_entering_triton_swmm_processing",
            "tests/test_hecras_launch_patches5.py::test_a_non_hecras_model_still_takes_the_triton_swmm_processing_path",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_cli_05_run_experiment.py",
        "tk = Toolkit(SimpleNamespace(analysis=SimpleNamespace(run=_spy)))",
        ("tests/test_cli_05_run_experiment.py::test_toolkit_run_refuses_unknown_mode",),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_cli_05_run_experiment.py",
        'monkeypatch.setattr(eb, "run_experiment", fn)',
        (
            "tests/test_cli_05_run_experiment.py::test_mode_invalid_value_is_a_usage_error",
            "tests/test_cli_05_run_experiment.py::test_mode_overwrite_is_refused",
            "tests/test_cli_05_run_experiment.py::test_mode_valid_values_reach_run_experiment[fresh]",
            "tests/test_cli_05_run_experiment.py::test_mode_valid_values_reach_run_experiment[resume]",
            "tests/test_cli_05_run_experiment.py::test_mode_default_is_resume",
            "tests/test_cli_05_run_experiment.py::test_failure_result_exits_3_and_prints_no_green",
            "tests/test_cli_05_run_experiment.py::test_partial_failure_result_names_failed_rules",
            "tests/test_cli_05_run_experiment.py::test_reporter_prints_producer_text_literally",
            "tests/test_cli_05_run_experiment.py::test_success_result_prints_detail_lines",
            "tests/test_cli_05_run_experiment.py::test_run_and_run_experiment_share_the_result_reporter",
            "tests/test_cli_05_run_experiment.py::test_override_force_rerun_reaches_run_experiment",
            "tests/test_cli_05_run_experiment.py::test_prepare_launch_inputs_model_reaches_run_experiment",
            "tests/test_cli_05_run_experiment.py::test_exception_class_maps_to_documented_code[CLIValidationError]",
            "tests/test_cli_05_run_experiment.py::test_exception_class_maps_to_documented_code[ConfigurationError]",
            "tests/test_cli_05_run_experiment.py::test_exception_class_maps_to_documented_code[WorkflowPlanningError]",
            "tests/test_cli_05_run_experiment.py::test_exception_class_maps_to_documented_code[WorkflowError]",
            "tests/test_cli_05_run_experiment.py::test_exception_class_maps_to_documented_code[CompilationError]",
            "tests/test_cli_05_run_experiment.py::test_exception_class_maps_to_documented_code[SimulationError]",
            "tests/test_cli_05_run_experiment.py::test_exception_class_maps_to_documented_code[ProcessingError]",
            "tests/test_cli_05_run_experiment.py::test_exception_class_maps_to_documented_code[pydantic.ValidationError]",
            "tests/test_cli_05_run_experiment.py::test_exception_class_maps_to_documented_code[RuntimeError]",
            "tests/test_cli_05_run_experiment.py::test_schema_invalid_config_exits_2",
            "tests/test_cli_05_run_experiment.py::test_exit_1_is_not_a_run_experiment_code",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_review_launch_split.py",
        'monkeypatch.setattr(workflow_module.SnakemakeWorkflowBuilder, "_stage_reprocess_snakefile", _stage)',
        ("tests/test_review_launch_split.py::test_submit_reprocess_workflow_forwards_every_staging_argument",),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_cleanup_orphans_on_run.py",
        'return_value={"success": True, "mode": "local", "snakefile_path": None, "message": "ok"},',
        ("tests/test_cleanup_orphans_on_run.py::test_run_cleans_when_flag_true",),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_synth_07_reprocess.py",
        'lambda **kwargs: {"success": True, "mode": "tmux", "job_id": None, "session_name": None},',
        ("tests/test_synth_07_reprocess.py::test_dry_run_submit_workflow_leaves_no_orchestrator_sentinel",),
    ),
    _Excuse(
        _REFUSES,
        "tests/test_planning_cruft_code.py",
        'with pytest.raises(TypeError, match="events"):',
        ("tests/test_planning_cruft_code.py::test_run_accepts_no_events_argument",),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_report_config_run_entry.py",
        'monkeypatch.setattr(analysis, "_build_sifs_prestep", _raise, raising=False)',
        (
            "tests/test_report_config_run_entry.py::test_run_records_the_run_entry_config",
            "tests/test_report_config_run_entry.py::test_control_run_without_report_config_records_none",
        ),
    ),
    _Excuse(
        _REFUSES,
        "tests/test_unread_settings_rulings.py",
        "with pytest.raises(ConfigurationError) as exc:",
        ("tests/test_unread_settings_rulings.py::test_run_experiment_verifies_the_pin_digest_before_anything_else",),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_cli_06_run_mode_flags.py",
        'monkeypatch.setattr(hhemt.analysis, "TRITONSWMM_analysis", _Analysis)',
        (
            "tests/test_cli_06_run_mode_flags.py::test_overwrite_forwards_a_different_run_argument_than_resume",
            "tests/test_cli_06_run_mode_flags.py::test_overwrite_forwards_force_rerun_all",
            "tests/test_cli_06_run_mode_flags.py::test_overwrite_contradicted_by_another_force_rerun_value_is_refused",
            "tests/test_cli_06_run_mode_flags.py::test_mode_reaches_run_as_the_from_scratch_boolean[default-resumes]",
            "tests/test_cli_06_run_mode_flags.py::test_mode_reaches_run_as_the_from_scratch_boolean[resume]",
            "tests/test_cli_06_run_mode_flags.py::test_mode_reaches_run_as_the_from_scratch_boolean[fresh]",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_cli_07_run_flag_combinations.py",
        'monkeypatch.setattr(hhemt.analysis, "TRITONSWMM_analysis", _Analysis)',
        (
            "tests/test_cli_07_run_flag_combinations.py::test_control_mode_fresh_alone_reaches_the_fresh_branch",
            "tests/test_cli_07_run_flag_combinations.py::test_overwrite_never_cancels_mode_fresh",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_cli_08_experiment_cluster_resolution.py",
        'monkeypatch.setattr(eb, "run_experiment", _fake)',
        (
            "tests/test_cli_08_experiment_cluster_resolution.py::test_experiment_verbs_resolve_the_cluster_one_way[run-experiment-one-declared-no-flag]",
            "tests/test_cli_08_experiment_cluster_resolution.py::test_experiment_verbs_resolve_the_cluster_one_way[run-experiment-two-declared-no-flag]",
            "tests/test_cli_08_experiment_cluster_resolution.py::test_experiment_verbs_resolve_the_cluster_one_way[run-experiment-zero-declared-no-flag]",
            "tests/test_cli_08_experiment_cluster_resolution.py::test_experiment_verbs_resolve_the_cluster_one_way[run-experiment-two-declared-flag-names-one]",
            "tests/test_cli_08_experiment_cluster_resolution.py::test_experiment_verbs_resolve_the_cluster_one_way[run-experiment-control-one-declared-matching-flag]",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_cli_10_experiment_verbs.py",
        'monkeypatch.setattr(hhemt.analysis, "TRITONSWMM_analysis", _Analysis)',
        ("tests/test_cli_10_experiment_verbs.py::test_run_status_prints_the_status_report_verbatim",),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_cli_10_experiment_verbs.py",
        'monkeypatch.setattr(eb, "build_case_from_definition", _fake_build)',
        (
            "tests/test_cli_10_experiment_verbs.py::test_test_analysis_calls_analysis_test_and_exits_on_its_outcome[all-ok]",
            "tests/test_cli_10_experiment_verbs.py::test_test_analysis_calls_analysis_test_and_exits_on_its_outcome[one-fails]",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_cli_11_experiment_verb_output.py",
        'monkeypatch.setattr(eb, "build_case_from_definition", _fake_build)',
        (
            "tests/test_cli_11_experiment_verb_output.py::test_printed_directory_is_the_one_returned[test-analysis-test-root]",
            "tests/test_cli_11_experiment_verb_output.py::test_printed_directory_survives_wrapping_and_emoji_codes[test-analysis-longer-than-80-columns]",
            "tests/test_cli_11_experiment_verb_output.py::test_printed_directory_survives_wrapping_and_emoji_codes[test-analysis-colon-word-component]",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_cli_12_run_from_scratch.py",
        'monkeypatch.setattr(hhemt.analysis, "TRITONSWMM_analysis", _Analysis)',
        (
            "tests/test_cli_12_run_from_scratch.py::test_mode_fresh_alone_selects_fresh_and_the_retired_flags_are_refused",
        ),
    ),
    _Excuse(
        _REFUSES,
        "tests/test_experiment_definition_runner.py",
        'pytest.fail("gate should refuse before build")',
        ("tests/test_experiment_definition_runner.py::test_run_experiment_non_tty_refuses_override",),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_experiment_definition_runner.py",
        'monkeypatch.setattr(eb, "build_case_from_definition", lambda *a, **k: _FakeTk())',
        (
            "tests/test_experiment_definition_runner.py::test_run_experiment_assume_yes_proceeds",
            "tests/test_experiment_definition_runner.py::test_run_experiment_wait_autodetect[None-False-12345-True]",
            "tests/test_experiment_definition_runner.py::test_run_experiment_wait_autodetect[None-False-None-False]",
            "tests/test_experiment_definition_runner.py::test_run_experiment_wait_autodetect[None-True-12345-False]",
            "tests/test_experiment_definition_runner.py::test_run_experiment_wait_autodetect[True-False-None-True]",
            "tests/test_experiment_definition_runner.py::test_run_experiment_wait_autodetect[False-False-12345-False]",
            "tests/test_experiment_definition_runner.py::test_run_experiment_threads_override_force_rerun_to_tk_run",
            "tests/test_experiment_definition_runner.py::test_run_experiment_forwards_mode_to_tk_run",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_reprocess_delete_r8.py",
        "analysis._workflow_builder.submit_reprocess_delete_workflow = _fake",
        (
            "tests/test_reprocess_delete_r8.py::test_nonsensitivity_explicit_local_execution_mode_is_not_overridden",
            "tests/test_reprocess_delete_r8.py::test_nonsensitivity_failed_scoped_delete_raises_instead_of_consolidating_stale",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_reprocess_rebuild_invalidation.py",
        '"submit_reprocess_delete_workflow",',
        (
            "tests/test_reprocess_rebuild_invalidation.py::test_reprocess_regenerate_slurm_route_clears_flags_and_logs",
            "tests/test_reprocess_rebuild_invalidation.py::test_reprocess_regenerate_slurm_route_clears_log_nonsensitivity",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_reprocess_rebuild_invalidation.py",
        '"submit_reprocess_workflow",',
        ("tests/test_reprocess_rebuild_invalidation.py::test_reprocess_consolidate_inprocess_preserves_processed",),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_sensitivity_force_rerun_applied_once.py",
        "submit_workflow=_stop,",
        (
            "tests/test_sensitivity_force_rerun_applied_once.py::test_sensitivity_submit_applies_force_rerun_once[True]",
            "tests/test_sensitivity_force_rerun_applied_once.py::test_sensitivity_submit_applies_force_rerun_once[False]",
            "tests/test_sensitivity_force_rerun_applied_once.py::test_plain_submit_still_applies_force_rerun[True]",
            "tests/test_sensitivity_force_rerun_applied_once.py::test_plain_submit_still_applies_force_rerun[False]",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_version_migration_state.py",
        'return_value={"success": True, "mode": "local", "snakefile_path": None, "message": "ok"},',
        ("tests/test_version_migration_state.py::test_analysis_run_stamps_version_file",),
    ),
    _Excuse(
        _REFUSES,
        "tests/test_workflow_1job_sbatch_generation.py",
        'with pytest.raises(ConfigurationError, match="override_hpc_total_nodes"):',
        ("tests/test_workflow_1job_sbatch_generation.py::test_override_hpc_total_nodes_wrong_mode",),
    ),
    _Excuse(
        _REFUSES,
        "tests/test_workflow_1job_sbatch_generation.py",
        'with pytest.raises(ConfigurationError, match="extra_sbatch_args is only valid"):',
        ("tests/test_workflow_1job_sbatch_generation.py::test_extra_sbatch_args_wrong_mode",),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_workflow_queued_sentinel_adoption.py",
        'monkeypatch.setattr(SnakemakeWorkflowBuilder, "_submit_tmux_workflow", _fake_submit)',
        (
            "tests/test_workflow_queued_sentinel_adoption.py::test_sensitivity_batch_job_call_site_passes_the_adopted_token_count",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_workflow_queued_sentinel_adoption.py",
        'monkeypatch.setattr(type(builder), "_submit_tmux_workflow", _fake_submit)',
        (
            "tests/test_workflow_queued_sentinel_adoption.py::test_multisim_batch_job_call_site_passes_the_adopted_token_count",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_workflow_retry_policy.py",
        'patch.object(SnakemakeWorkflowBuilder, "_submit_single_job_workflow", return_value=submitted),',
        (
            "tests/test_workflow_retry_policy.py::test_waited_single_job_run_is_swept",
            "tests/test_workflow_retry_policy.py::test_waited_single_job_run_reads_every_error_path_spelling[i-two-timestamps]",
            "tests/test_workflow_retry_policy.py::test_waited_single_job_run_reads_every_error_path_spelling[ii-user-error-line]",
            "tests/test_workflow_retry_policy.py::test_waited_single_job_run_reads_every_error_path_spelling[iii-short-spelling]",
            "tests/test_workflow_retry_policy.py::test_waited_single_job_run_reads_every_error_path_spelling[iv-long-prefix]",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_workflow_single_job_wait.py",
        'patch.object(builder, "run_snakemake_local", return_value={"success": True}),',
        (
            "tests/test_workflow_single_job_wait.py::TestSubmitWorkflowIntegration::test_submit_workflow_passes_wait_parameter",
            "tests/test_workflow_single_job_wait.py::TestSubmitWorkflowIntegration::test_submit_workflow_default_no_wait",
        ),
    ),
    _Excuse(
        _REFUSES,
        "tests/test_cli_05_run_experiment.py",
        'assert "--prepare-launch-inputs was not given" in result.output + result.stderr',
        (
            "tests/test_cli_05_run_experiment.py::test_prepare_launch_inputs_model_without_the_prepare_flag_exits_2_naming_the_flag",
        ),
    ),
    # A prepare-only `run_experiment` returns before it reaches `tk.run`, and the built case is a stand-in.
    _Excuse(
        _STUBBED,
        "tests/test_review_1a3_launch_phases.py",
        'experiment_definition, "build_case_from_definition", lambda *a, **k: SimpleNamespace(analysis=analysis)',
        (
            "tests/test_review_1a3_launch_phases.py::test_dry_run_with_prepare_launch_inputs_prepares_nothing",
            "tests/test_review_1a3_launch_phases.py::test_a_named_model_of_a_combined_analysis_is_the_only_one_prepared_after_the_pin_and_override_checks",
            "tests/test_review_1a3_launch_phases.py::test_a_single_adapter_analysis_prepares_its_adapter_with_or_without_the_option[omitted]",
            "tests/test_review_1a3_launch_phases.py::test_a_single_adapter_analysis_prepares_its_adapter_with_or_without_the_option[naming-the-one-listed]",
        ),
    ),
    _Excuse(
        _REFUSES,
        "tests/test_review_1a3_launch_phases.py",
        'with pytest.raises(ConfigurationError, match="--prepare-launch-inputs-model must name") as refused:',
        (
            "tests/test_review_1a3_launch_phases.py::test_a_combined_analysis_without_a_named_model_is_refused_naming_the_option_and_the_listed_keys",
        ),
    ),
    _Excuse(
        _REFUSES,
        "tests/test_review_1a3_launch_phases.py",
        "with pytest.raises(ConfigurationError, match=\"'hecras2dpip' is not an adapter key the toolkit registers\"):",
        ("tests/test_review_1a3_launch_phases.py::test_an_unknown_model_key_is_refused_as_unregistered",),
    ),
    _Excuse(
        _REFUSES,
        "tests/test_review_1a3_launch_phases.py",
        "with pytest.raises(ConfigurationError, match=f\"'{unlisted}' is not listed by this analysis\"):",
        (
            "tests/test_review_1a3_launch_phases.py::test_a_registered_model_key_the_analysis_does_not_list_is_refused_as_unlisted",
        ),
    ),
    _Excuse(
        _REFUSES,
        "tests/test_review_1a3_launch_phases.py",
        "with pytest.raises(ConfigurationError, match=\"'tritonswmm' is not listed by this analysis\"):",
        (
            "tests/test_review_1a3_launch_phases.py::test_a_single_adapter_analysis_refuses_an_option_naming_another_key",
        ),
    ),
    _Excuse(
        _REFUSES,
        "tests/test_review_1a3_launch_phases.py",
        'with pytest.raises(ConfigurationError, match="--prepare-launch-inputs was not given"):',
        (
            "tests/test_review_1a3_launch_phases.py::test_the_model_option_without_prepare_launch_inputs_is_refused_before_anything_is_loaded",
        ),
    ),
    # The `.run()` of these rows is the stand-in master of tests/test_sensitivity_store_no_redundancy.py: it builds
    # the master tree and moves the member trees in place, and starts no workflow, so no solver build is involved.
    _Excuse(
        _STUBBED,
        "tests/test_sensitivity_store_no_redundancy.py",
        "Build the tree, write it in place with each member's tree moved before the next member's copy begins.",
        (
            "tests/test_sensitivity_store_no_redundancy.py::test_the_master_holds_member_summaries_and_series_equal_to_each_members_and_no_separate_series_store",
            "tests/test_sensitivity_store_no_redundancy.py::test_a_member_tree_is_removed_only_after_its_verified_copy_and_a_failed_read_back_keeps_it",
            "tests/test_sensitivity_store_no_redundancy.py::test_no_series_variable_is_stored_in_two_stores_under_clearing_and_the_walk_finds_the_trees_without_it",
            "tests/test_sensitivity_store_no_redundancy.py::test_a_summary_rebuild_without_member_trees_rewrites_the_summaries_and_leaves_the_series_byte_identical",
            "tests/test_sensitivity_store_no_redundancy.py::test_a_master_consolidation_interrupted_after_one_members_move_completes_without_copying_that_member_again",
            "tests/test_sensitivity_store_no_redundancy.py::test_a_kill_after_the_tree_delete_and_before_done_resumes_to_done_with_an_equal_master",
            "tests/test_sensitivity_store_no_redundancy.py::test_a_half_deleted_member_tree_with_the_record_pending_leaves_the_master_byte_identical_and_finishes",
            "tests/test_sensitivity_store_no_redundancy.py::test_the_member_reprocess_delete_with_the_tree_moved_exits_zero_and_touches_no_master",
            "tests/test_sensitivity_store_no_redundancy.py::test_the_masters_reprocess_delete_keeps_every_member_timeseries_branch_and_the_parameters",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_review_1d5_sensitivity_master.py",
        "from tests.test_sensitivity_store_no_redundancy import _Master, _Member",
        (
            "tests/test_review_1d5_sensitivity_master.py::test_with_clearing_on_a_member_tree_is_gone_before_the_next_member_copy_begins",
            "tests/test_review_1d5_sensitivity_master.py::test_the_observer_sees_every_tree_when_clearing_is_off_and_sees_none_held_when_driven_member_by_member",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_summary_store_clearing.py",
        "from tests.test_sensitivity_store_no_redundancy import _Master",
        (
            "tests/test_summary_store_clearing.py::test_the_master_holds_the_members_summaries_after_clearing_and_the_member_keeps_nothing",
            "tests/test_summary_store_clearing.py::test_the_master_keeps_cleared_member_slices_on_a_rebuild_and_the_branch_read_follows_the_moved_member",
        ),
    ),
    _Excuse(
        _REFUSES,
        "tests/test_license_gate.py",
        "# No workflow builder or scenario state: refusal must precede reads of either.",
        ("tests/test_license_gate.py::test_run_refuses_same_configuration_before_side_effects",),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_retrieval_prefetch.py",
        "_refuse_undefined_inflow_nodes=stop,",
        ("tests/test_retrieval_prefetch.py::test_run_entry_prefetches_each_system_before_any_other_entry_check",),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_runoff_source.py",
        'run_swmm_hydro_model=lambda **kwargs: calls.append(("run_swmm_hydro_model", kwargs)),',
        (
            "tests/test_runoff_source.py::test_the_swmm_source_drives_the_base_steps_in_the_base_order",
            "tests/test_runoff_source.py::test_a_different_runoff_source_drives_a_2d_run_through_the_one_interface",
            "tests/test_runoff_source.py::test_no_runoff_source_runs_when_the_hydrology_switch_is_off",
            "tests/test_runoff_source.py::test_the_stage_runs_its_source_once_per_call[False]",
            "tests/test_runoff_source.py::test_the_stage_runs_its_source_once_per_call[True]",
        ),
    ),
    _Excuse(
        _STUBBED,
        "tests/test_runoff_source.py",
        '"flooding": lambda s: _Recorder("flooding")}',
        ("tests/test_runoff_source.py::test_the_stage_runs_the_flooding_source_after_the_hydrology_source",),
    ),
    # In-process pyswmm execution of a loose network behind the SWMM venue guard: no TRITON-SWMM build is requested or
    # needed, and the test skips before running in a venue that does not permit SWMM execution.
    _Excuse(
        _REFUSES,
        "tests/test_runoff_source.py",
        'pytest.skip("executes SWMM; the declared venue does not permit that")',
        ("tests/test_runoff_source.py::test_the_flooding_source_closes_on_the_report_and_a_dry_event_is_recorded",),
    ),
)


@dataclass
class _Site:
    """One run-reaching call: where it is, whether it is a no-op by its own literals."""

    kind: str  # "attr" for a .run/.submit_workflow/.test call, "cli" for a command-line call
    where: str  # repo-relative "path:line"
    text: str  # the source line, stripped
    dry: bool
    help: bool
    attr: str | None = None  # the attribute name an "attr" site called; None for a "cli" site


@dataclass
class _Pending:
    """A command-line call whose command name is resolved per node, once fixtures are known."""

    app: object  # the click group the call dispatches into
    tokens: list[str]
    params: set[str]  # the caller's own parameters the argv expression mentions
    flags: frozenset[str]  # the flags every path to this argv carries
    where: str
    text: str


@dataclass
class _Facts:
    """What one function contributes to a call graph on its own, before any callee is followed."""

    sites: list[_Site] = field(default_factory=list)
    pending: list[_Pending] = field(default_factory=list)
    callees: list[object] = field(default_factory=list)


@dataclass
class _Reach:
    """The union of ``_Facts`` over every function reachable from one root."""

    sites: list[_Site] = field(default_factory=list)
    pending: list[_Pending] = field(default_factory=list)


class _Context:
    """The names a function's body can see: its globals, its own imports, its locals and its class."""

    def __init__(self, func, node: ast.AST, owner):
        """Index ``node``'s imports, assignments and parameters; ``owner`` is the class ``self`` means."""
        self.func = func
        self.node = node
        self.globals = func.__globals__
        self.owner = owner
        self.imports: dict[str, tuple[str | None, str | None, int, str | None]] = {}
        self.assignments: dict[str, list[ast.expr]] = {}
        args = node.args
        self.params = {a.arg for a in [*args.posonlyargs, *args.args, *args.kwonlyargs]}
        for extra in (args.vararg, args.kwarg):
            if extra is not None:
                self.params.add(extra.arg)
        for sub in ast.walk(node):
            if isinstance(sub, ast.Import):
                for alias in sub.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    target = alias.name if alias.asname else alias.name.split(".")[0]
                    self.imports[bound] = (target, None, 0, None)
            elif isinstance(sub, ast.ImportFrom):
                for alias in sub.names:
                    self.imports[alias.asname or alias.name] = (sub.module, alias.name, sub.level, None)
            elif isinstance(sub, ast.Assign):
                for target in sub.targets:
                    if isinstance(target, ast.Name):
                        self.assignments.setdefault(target.id, []).append(sub.value)
            elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
                if isinstance(sub.target, ast.Name) and sub.value is not None:
                    self.assignments.setdefault(sub.target.id, []).append(sub.value)


class _CallGraph:
    """Builds call graphs from live function objects and answers "what runs does this reach?"."""

    def __init__(self, scope_roots: tuple[Path, ...] | None = None, repo_root: Path | None = None):
        """Resolve the scope roots; the default is the three this module has always read.

        ``scope_roots`` are the files and directories whose calls the walk follows. The default is ``tests/``, the
        ``hhemt`` package and the root ``conftest.py``; importing ``hhemt`` here is what makes its files followable.
        A control that walks a synthetic tree passes its own roots and its own ``repo_root``, which every reported
        location is made relative to.
        """
        self._repo_root = Path(repo_root).resolve() if repo_root is not None else _REPO_ROOT
        if scope_roots is None:
            import hhemt

            roots = (_TESTS_DIR, Path(hhemt.__file__).resolve().parent, _REPO_ROOT / "conftest.py")
        else:
            roots = tuple(Path(root).resolve() for root in scope_roots)
        self._scope_roots = roots
        self._trees: dict[str, tuple[dict[int, ast.AST], list[str]]] = {}
        self._facts: dict[object, _Facts] = {}
        self._reach: dict[object, _Reach] = {}
        self._return_tokens_cache: dict[object, tuple[list[str], set[str], frozenset[str]]] = {}
        self._command_sites: dict[int, list[_Site]] = {}
        self._app_cache: dict[int, object] = {}
        self._reach_functions: dict[object, frozenset] = {}
        self._tree_cache: dict[object, tuple[str, str | None]] = {}
        self.gates = _GateRecorder(self)

    # -- source access ------------------------------------------------------------------------

    def in_scope(self, path: str) -> bool:
        """True when ``path`` is a file whose calls the walk follows: under or equal to a scope root."""
        try:
            resolved = Path(path).resolve()
        except OSError:
            return False
        return any(root == resolved or root in resolved.parents for root in self._scope_roots)

    def _parsed(self, path: str) -> tuple[dict[int, ast.AST], list[str]]:
        """Parse ``path`` once; return its function defs keyed by first source line, and its lines."""
        if path not in self._trees:
            source = Path(path).read_text(encoding="utf-8")
            defs: dict[int, ast.AST] = {}
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                    defs[first] = node
            self._trees[path] = (defs, source.splitlines())
        return self._trees[path]

    def _line(self, path: str, lineno: int) -> str:
        """The stripped source line ``lineno`` of ``path``."""
        lines = self._parsed(path)[1]
        return lines[lineno - 1].strip() if 0 < lineno <= len(lines) else ""

    def _where(self, path: str, lineno: int) -> str:
        """``path:lineno`` with ``path`` relative to the repository root when it lies under it."""
        return f"{self.relative(path)}:{lineno}"

    def relative(self, path: str) -> str:
        """``path`` relative to the repository root when it lies under it, else as given."""
        try:
            return str(Path(path).resolve().relative_to(self._repo_root))
        except ValueError:
            return str(Path(path))

    # -- resolving names to objects -----------------------------------------------------------

    def _owner_class(self, func):
        """The class a method was defined in, found from ``__qualname__`` through its module globals."""
        parts = func.__qualname__.split(".")
        if len(parts) < 2 or parts[-2] == "<locals>":
            return None
        obj = func.__globals__.get(parts[0])
        for part in parts[1:-1]:
            obj = getattr(obj, part, None)
        return obj if isinstance(obj, type) else None

    def _import_object(self, ctx: _Context, name: str):
        """The object an ``import`` statement inside ``ctx``'s function binds to ``name``, or None."""
        module, attr, level, _ = ctx.imports[name]
        try:
            if level:
                package = ctx.globals.get("__package__") or ""
                module = importlib.util.resolve_name("." * level + (module or ""), package)
            obj = importlib.import_module(module)
            if attr is None:
                return obj
            if hasattr(obj, attr):
                return getattr(obj, attr)
            return importlib.import_module(f"{module}.{attr}")
        except Exception:  # noqa: BLE001 -- an unimportable name is simply not followed
            return None

    def resolve(self, expr: ast.AST, ctx: _Context):
        """The module, class or function ``expr`` names statically, or None.

        Only names (through imports, globals and the owner class for ``self``/``cls``) and
        attribute chains over modules and classes resolve. A method called on an instance does
        not: its receiver's type is not knowable without running the code.
        """
        if isinstance(expr, ast.Name):
            if expr.id in ("self", "cls"):
                return ctx.owner
            if expr.id in ctx.params:
                return None
            if expr.id in ctx.imports:
                return self._import_object(ctx, expr.id)
            return ctx.globals.get(expr.id)
        if isinstance(expr, ast.Attribute):
            base = self.resolve(expr.value, ctx)
            if inspect.ismodule(base):
                if hasattr(base, expr.attr):
                    return getattr(base, expr.attr)
                try:
                    return importlib.import_module(f"{base.__name__}.{expr.attr}")
                except Exception:  # noqa: BLE001 -- see _import_object
                    return None
            if isinstance(base, type):
                return getattr(base, expr.attr, None)
        return None

    def _followable(self, obj):
        """The plain function behind ``obj`` when it is a function or method in scope, else None."""
        if inspect.ismethod(obj):
            obj = obj.__func__
        if not inspect.isfunction(obj):
            return None
        obj = inspect.unwrap(obj)
        code = getattr(obj, "__code__", None)
        if code is None or not self.in_scope(code.co_filename):
            return None
        return obj

    # -- argv tokens --------------------------------------------------------------------------

    def _collect(
        self, expr: ast.AST, ctx: _Context, tokens: list[str], params: set[str], depth: int, seen: set
    ) -> frozenset[str]:
        """Append to ``tokens`` every string ``expr`` spells out; add the caller's parameters it uses to ``params``.

        Returns the flags (``--dry-run``, ``--help``) the argv CERTAINLY carries: those on every
        path that can produce it. A name bound more than once, or a helper with more than one
        ``return``, contributes only the flags every binding or return carries, so a sibling
        binding that is dry never makes a real call beside it a no-op. ``tokens`` stays a union,
        because the command name is resolved from every spelling.

        Literals, f-string literal parts, list/tuple/``+`` composition, locals assigned in the
        function, module-level constants and the returned strings of an in-scope helper resolve.
        Anything else contributes nothing; a parameter it mentions is recorded so the node can
        supply its fixture or parametrize value later.
        """
        if depth > _DEPTH_LIMIT:
            return frozenset()
        if isinstance(expr, ast.Constant):
            if isinstance(expr.value, str):
                new = expr.value.split() if expr.value.startswith("hhemt ") else [expr.value]
                tokens.extend(new)
                return frozenset(t for t in new if t in _FLAGS)
            return frozenset()
        if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
            return frozenset().union(*(self._collect(e, ctx, tokens, params, depth + 1, seen) for e in expr.elts))
        if isinstance(expr, ast.Starred):
            return self._collect(expr.value, ctx, tokens, params, depth + 1, seen)
        if isinstance(expr, ast.BinOp):
            left = self._collect(expr.left, ctx, tokens, params, depth + 1, seen)
            return left | self._collect(expr.right, ctx, tokens, params, depth + 1, seen)
        if isinstance(expr, ast.JoinedStr):
            return frozenset().union(*(self._collect(v, ctx, tokens, params, depth + 1, seen) for v in expr.values))
        if isinstance(expr, ast.FormattedValue):
            return self._collect(expr.value, ctx, tokens, params, depth + 1, seen)
        if isinstance(expr, ast.Name):
            return self._collect_name(expr.id, ctx, tokens, params, depth, seen)
        if isinstance(expr, ast.Call):
            return self._collect_call(expr, ctx, tokens, params, depth, seen)
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Name) and sub.id in ctx.params:
                params.add(sub.id)
        return frozenset()

    def _collect_name(self, name: str, ctx: _Context, tokens, params, depth, seen) -> frozenset[str]:
        """Resolve a variable: its local assignments, else a parameter, else a module-level string list.

        The certain flags of a name bound more than once are the INTERSECTION over its bindings.
        """
        if name in ctx.assignments and (id(ctx.node), name) not in seen:
            seen.add((id(ctx.node), name))
            per_binding = [self._collect(v, ctx, tokens, params, depth + 1, seen) for v in ctx.assignments[name]]
            return frozenset.intersection(*per_binding) if per_binding else frozenset()
        if name in ctx.params:
            params.add(name)
            return frozenset()
        live = ctx.globals.get(name)
        found = (
            [live]
            if isinstance(live, str)
            else [i for i in live if isinstance(i, str)]
            if isinstance(live, (list, tuple))
            else []
        )
        tokens.extend(found)
        return frozenset(t for t in found if t in _FLAGS)

    def _collect_call(self, call: ast.Call, ctx: _Context, tokens, params, depth, seen) -> frozenset[str]:
        """Resolve ``list(x)``/``.split()``/``shlex.split(x)``-style wrappers and in-scope helper returns."""
        func = call.func
        wrapper = isinstance(func, ast.Name) and func.id in ("list", "tuple", "sorted", "set", "str")
        wrapper = wrapper or (isinstance(func, ast.Attribute) and func.attr in ("split", "copy"))
        if wrapper:
            certain: frozenset[str] = frozenset()
            if isinstance(func, ast.Attribute):
                certain |= self._collect(func.value, ctx, tokens, params, depth + 1, seen)
            for arg in call.args:
                certain |= self._collect(arg, ctx, tokens, params, depth + 1, seen)
            return certain
        helper = self._followable(self.resolve(func, ctx))
        if helper is not None:
            found, _, certain = self._return_tokens(helper, depth + 1)
            tokens.extend(found)
            return certain
        for sub in ast.walk(call):
            if isinstance(sub, ast.Name) and sub.id in ctx.params:
                params.add(sub.id)
        return frozenset()

    def _return_tokens(self, func, depth: int = 0) -> tuple[list[str], set[str], frozenset[str]]:
        """What a function's ``return``/``yield`` expressions spell out: strings, parameters used, certain flags.

        The certain flags are those carried by EVERY return path.
        """
        if func in self._return_tokens_cache:
            return self._return_tokens_cache[func]
        self._return_tokens_cache[func] = ([], set(), frozenset())
        ctx = self._context(func)
        tokens: list[str] = []
        params: set[str] = set()
        per_return: list[frozenset[str]] = []
        if ctx is not None:
            for sub in ast.walk(ctx.node):
                if isinstance(sub, (ast.Return, ast.Yield)) and sub.value is not None:
                    per_return.append(self._collect(sub.value, ctx, tokens, params, depth, set()))
        certain = frozenset.intersection(*per_return) if per_return else frozenset()
        self._return_tokens_cache[func] = (tokens, params, certain)
        return tokens, params, certain

    # -- per-function facts -------------------------------------------------------------------

    def _context(self, func) -> _Context | None:
        """The ``_Context`` of ``func``, or None when its definition cannot be found in its file."""
        code = getattr(func, "__code__", None)
        if code is None or not self.in_scope(code.co_filename):
            return None
        node = self._parsed(code.co_filename)[0].get(code.co_firstlineno)
        if node is None:
            return None
        return _Context(func, node, self._owner_class(func))

    def _is_subprocess(self, receiver: ast.AST, ctx: _Context) -> bool:
        """True when ``receiver`` is the ``subprocess`` module, whose ``run`` starts no workflow."""
        return self.resolve(receiver, ctx) is importlib.import_module("subprocess")

    def _is_process_launch(self, callee: ast.AST, ctx: _Context) -> bool:
        """True when ``callee`` is a ``subprocess`` function or ``os.system``/``os.popen``, which start a child."""
        if not isinstance(callee, ast.Attribute):
            return False
        base = self.resolve(callee.value, ctx)
        return base is importlib.import_module("subprocess") or (
            base is importlib.import_module("os") and callee.attr in ("system", "popen")
        )

    def _app_for(self, expr: ast.AST, ctx: _Context):
        """The click group a ``invoke(app, ...)`` first argument names, or None when it is not an app."""
        obj = self.resolve(expr, ctx)
        if obj is None:
            return None
        key = id(obj)
        if key not in self._app_cache:
            try:
                import typer.main

                group = typer.main.get_command(obj) if hasattr(obj, "registered_commands") else obj
                # Duck-typed: typer vendors its own click, so `isinstance(group, click.Command)` is False.
                self._app_cache[key] = group if hasattr(group, "callback") else None
            except Exception:  # noqa: BLE001 -- a non-app first argument is simply not a CLI call
                self._app_cache[key] = None
        return self._app_cache[key]

    def _hhemt_app(self):
        """The click group of the package's own CLI, the target of every child ``hhemt`` call."""
        import typer.main

        from hhemt.cli import app

        return typer.main.get_command(app)

    def facts(self, func) -> _Facts:
        """The sites, pending CLI calls and followable callees found in ``func``'s own body."""
        if func in self._facts:
            return self._facts[func]
        facts = _Facts()
        self._facts[func] = facts
        ctx = self._context(func)
        if ctx is None:
            return facts
        path = func.__code__.co_filename
        for call in (n for n in ast.walk(ctx.node) if isinstance(n, ast.Call)):
            where = self._where(path, call.lineno)
            text = self._line(path, call.lineno)
            callee = call.func
            if isinstance(callee, ast.Attribute) and callee.attr in _RUN_ATTRS:
                if not self._is_subprocess(callee.value, ctx):
                    dry = any(
                        kw.arg == "dry_run" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                        for kw in call.keywords
                    )
                    facts.sites.append(_Site("attr", where, text, dry, False, callee.attr))
                    continue
            if self._cli_call(call, ctx, facts, where, text):
                continue
            target = self._followable(self.resolve(callee, ctx))
            if target is not None:
                facts.callees.append(target)
        return facts

    def _cli_call(self, call: ast.Call, ctx: _Context, facts: _Facts, where: str, text: str) -> bool:
        """Record ``call`` as a pending CLI call when it is ``invoke(app, argv)`` or a child ``hhemt`` call."""
        callee = call.func
        name = callee.attr if isinstance(callee, ast.Attribute) else getattr(callee, "id", "")
        if name == "invoke" and len(call.args) >= 2:
            app = self._app_for(call.args[0], ctx)
            if app is None:
                return False
            tokens: list[str] = []
            params: set[str] = set()
            flags = self._collect(call.args[1], ctx, tokens, params, 0, set())
            facts.pending.append(_Pending(app, tokens, params, flags, where, text))
            return True
        if not self._is_process_launch(callee, ctx):
            return False
        tokens, params = [], set()
        flags: frozenset[str] = frozenset()
        for arg in [*call.args, *(kw.value for kw in call.keywords)]:
            flags |= self._collect(arg, ctx, tokens, params, 0, set())
        if any(tok == "hhemt" or tok.endswith("/hhemt") for tok in tokens):
            facts.pending.append(_Pending(self._hhemt_app(), tokens, params, flags, where, text))
            return True
        return False

    def reach(self, root) -> _Reach:
        """Everything reachable from ``root``: each function in scope walked once, breadth first."""
        if root in self._reach:
            return self._reach[root]
        out = _Reach()
        seen = {root}
        queue = [root]
        while queue:
            facts = self.facts(queue.pop())
            out.sites.extend(facts.sites)
            out.pending.extend(facts.pending)
            for callee in facts.callees:
                if callee not in seen:
                    seen.add(callee)
                    queue.append(callee)
        self._reach[root] = out
        return out

    # -- command-line calls -------------------------------------------------------------------

    def _commands_named(self, group, tokens: list[str]) -> list:
        """The click commands ``tokens`` name inside ``group``, descending through nested groups.

        A named group contributes its own callback, because click runs a group's callback
        before its subcommand's (``hhemt test analysis`` is itself a group whose callback calls
        ``.test()``). A group named with no callback and no subcommand after it contributes
        nothing: click prints its command list and no workflow is reached.
        """
        found = []
        for tok in tokens:
            cmd = group.commands.get(tok) if hasattr(group, "commands") else None
            if cmd is None:
                continue
            found.append(cmd)
            if hasattr(cmd, "commands"):
                found.extend(self._commands_named(cmd, [t for t in tokens if t != tok]))
        return found

    def _callback_sites(self, cmd, depth: int) -> list[_Site]:
        """The run sites reachable from a click command's callback, memoized per command."""
        key = id(cmd)
        if key not in self._command_sites:
            self._command_sites[key] = []
            callback = self._followable(cmd.callback) if cmd.callback else None
            if callback is not None:
                self._command_sites[key] = self.finalize(self.reach(callback), {}, {}, depth + 1)
        return self._command_sites[key]

    def finalize(
        self,
        reach: _Reach,
        extra: dict[str, list[str]],
        extra_flags: dict[str, frozenset[str]],
        depth: int = 0,
    ) -> list[_Site]:
        """All run sites in ``reach``, with each pending CLI call resolved to a site or dropped.

        ``extra`` maps a parameter name to the strings its fixture or parametrize value spells
        out for this node; ``extra_flags`` maps it to the flags that value CERTAINLY carries
        (those on every return path of a fixture; those of the one value of a parametrize id).
        A pending call becomes a site only when a command it names has a
        callback that reaches a run; one that names no registered command is dropped.
        """
        sites = list(reach.sites)
        if depth > 3:
            return sites
        for pend in reach.pending:
            tokens = list(pend.tokens)
            for param in pend.params:
                tokens.extend(extra.get(param, []))
            if not any(self._callback_sites(cmd, depth) for cmd in self._commands_named(pend.app, tokens)):
                continue
            flags = pend.flags.union(*(extra_flags.get(p, frozenset()) for p in pend.params))
            sites.append(_Site("cli", pend.where, pend.text, _DRY_FLAG in flags, _HELP_FLAG in flags))
        return sites

    # -- the tree-emptiness dimension ---------------------------------------------------------

    def _defining_file(self, obj) -> str | None:
        """The basename of the file ``obj`` is defined in, or None when it has no readable source."""
        if isinstance(obj, type):
            try:
                return Path(inspect.getfile(obj)).name
            except (TypeError, OSError):
                return None
        code = getattr(obj, "__code__", None)
        return Path(code.co_filename).name if code is not None else None

    @staticmethod
    def _literal_bool(call: ast.Call, name: str) -> bool | None:
        """The boolean ``call`` passes for keyword ``name`` as a literal, or None when it passes none."""
        for keyword in call.keywords:
            value = keyword.value
            if keyword.arg == name and isinstance(value, ast.Constant) and isinstance(value.value, bool):
                return value.value
        return None

    def _reachable_functions(self, root) -> frozenset:
        """Every in-scope function reachable from ``root``, ``root`` included, each followed once."""
        if root in self._reach_functions:
            return self._reach_functions[root]
        seen = {root}
        queue = [root]
        while queue:
            for callee in self.facts(queue.pop()).callees:
                if callee not in seen:
                    seen.add(callee)
                    queue.append(callee)
        self._reach_functions[root] = frozenset(seen)
        return self._reach_functions[root]

    def _call_tree_class(self, call: ast.Call, ctx: _Context, path: str) -> tuple[str, str | None] | None:
        """The tree class ONE call supplies, or None when the call names no case factory.

        ``share_scratch_root=True`` is tested before ``start_from_scratch=True`` because it is the
        builder's own precedence: a build that opts back into the shared root is cache-backed even
        though it also wipes. A literal False, a non-literal argument and an absent argument all
        read the shared cache, since the builder's default is False.

        The factory test is the resolved callable's own ``__name__`` prefix, not its module alone:
        those two modules also hold helpers that supply no tree, and treating a helper as a factory
        would report a cache-backed closure where there is none.
        """
        callee = call.func
        name = callee.attr if isinstance(callee, ast.Attribute) else getattr(callee, "id", "")
        evidence = f"{self._where(path, call.lineno)} {self._line(path, call.lineno)}"
        if name in _CLONE_FACTORY_NAMES:
            return _TREE_OVERRIDE_ISOLATED, evidence
        target = self.resolve(callee, ctx)
        resolved_name = getattr(target, "__name__", name)
        if self._defining_file(target) not in _CASE_FACTORY_MODULES:
            return None
        if not resolved_name.startswith(_CASE_FACTORY_PREFIX):
            return None
        if self._literal_bool(call, "share_scratch_root") is True:
            return _TREE_CACHE_BACKED, evidence
        if self._literal_bool(call, "start_from_scratch") is True:
            return _TREE_OVERRIDE_ISOLATED, evidence
        return _TREE_CACHE_BACKED, evidence

    def _function_tree_class(self, func) -> tuple[str, str | None]:
        """The highest tree class ``func``'s OWN body supplies, with the evidence that decided it."""
        if func in self._tree_cache:
            return self._tree_cache[func]
        self._tree_cache[func] = (_TREE_EMPTY, None)
        best: tuple[str, str | None] = (_TREE_EMPTY, None)
        ctx = self._context(func)
        if ctx is not None:
            path = func.__code__.co_filename
            for call in (node for node in ast.walk(ctx.node) if isinstance(node, ast.Call)):
                found = self._call_tree_class(call, ctx, path)
                if found is not None and _TREE_RANK[found[0]] > _TREE_RANK[best[0]]:
                    best = found
        self._tree_cache[func] = best
        return best

    def tree_class_of(self, roots) -> tuple[str, str | None]:
        """The highest tree class across everything ``roots`` reach, with the evidence for it.

        Candidates are ordered by (root index, file, first line) before the maximum is taken, so a
        tie between two equal-ranked functions resolves deterministically and toward the node's OWN
        function: the artifact's evidence string must not vary between two runs over one tree.
        """
        best: tuple[str, str | None] = (_TREE_EMPTY, None)
        candidates = [
            (index, func.__code__.co_filename, func.__code__.co_firstlineno, func)
            for index, root in enumerate(roots)
            for func in self._reachable_functions(root)
        ]
        for _, _, _, func in sorted(candidates, key=lambda candidate: candidate[:3]):
            found = self._function_tree_class(func)
            if _TREE_RANK[found[0]] > _TREE_RANK[best[0]]:
                best = found
        return best

    # -- one collected item -------------------------------------------------------------------

    def describe(self, item, gate: bool = False) -> dict:
        """One collected item as plain data: its node id, coverage, run sites and tree class.

        ``gate`` adds the record the cluster-only membership accounting reads: the item's gate roots, its
        callspec values and its collected skip, skipif and xfail marks, under the key ``gate``.
        """
        func = getattr(item, "function", None)
        roots = []
        extra: dict[str, list[str]] = {}
        extra_flags: dict[str, frozenset[str]] = {}
        if func is not None:
            top = self._followable(func)
            if top is not None:
                roots.append(top)
            info = getattr(item, "_fixtureinfo", None)
            defs = getattr(info, "name2fixturedefs", {}) if info is not None else {}
            for name in item.fixturenames:
                for fixturedef in defs.get(name, ()):
                    fn = self._followable(fixturedef.func)
                    if fn is not None:
                        roots.append(fn)
                        found, _, certain = self._return_tokens(fn)
                        if found:
                            extra.setdefault(name, []).extend(found)
                        # An override chain defines the name more than once: only a flag every
                        # definition carries on every return path is certain.
                        extra_flags[name] = extra_flags[name] & certain if name in extra_flags else certain
            callspec = getattr(item, "callspec", None)
            for name, value in (getattr(callspec, "params", None) or {}).items():
                values = value if isinstance(value, (list, tuple)) else [value]
                strings = [v for v in values if isinstance(v, str)]
                extra.setdefault(name, []).extend(strings)
                extra_flags[name] = frozenset(v for v in strings if v in _FLAGS)
        sites: list[_Site] = []
        for root in roots:
            sites.extend(self.finalize(self.reach(root), extra, extra_flags))
        unique = {(s.kind, s.where): s for s in sites}
        tree, evidence = self.tree_class_of(roots) if unique else (None, None)
        described = {
            "id": item.nodeid,
            "covered": item.get_closest_marker("compile_tier") is not None,
            "golden": _is_golden_backed(item.fixturenames),
            "skip": any(mark.name == "skip" for mark in item.iter_markers()),
            "sites": [vars(s) for s in unique.values()],
            "tree": tree,
            "tree_evidence": evidence,
            "completed_fixture": next((name for name in item.fixturenames if _is_completed_fixture(name)), None),
        }
        if tree == _TREE_EMPTY:
            described["fixtures"] = sorted(item.fixturenames)
        if gate:
            described["gate"] = self.gates.describe_item(item, roots)
        return described


# ---- the gate record: what the cluster-only membership accounting reads from the walk --------------------------

# Executable base names whose launch or probe names a cluster capability. A refusal aid only: a token here can make
# a verdict refuse more, never less. Completeness rests on finding every outcome call, mark and launch by resolved
# identity, not on this list.
CAPABILITY_TOKENS = frozenset(
    {
        "sbatch",
        "srun",
        "salloc",
        "squeue",
        "sacct",
        "scancel",
        "mpirun",
        "mpiexec",
        "nvidia-smi",
        "rocm-smi",
        "nvcc",
        "module",
    }
)
_FS_PROBES = frozenset({"exists", "is_file", "is_dir", "isfile", "isdir"})
_MARK_NAMES = frozenset({"skip", "skipif", "xfail"})
_SIMPLE_TYPES = (str, int, float, bool, type(None))
_VALUE_CALL_KINDS = {ast.Call: "call-result", ast.Subscript: "subscript", ast.Lambda: "lambda"}


class _ModuleContext:
    """A ``_Context`` stand-in for the top-level statements of a module: its globals and nothing local."""

    def __init__(self, module):
        """Index nothing: a module's imports are already in its globals."""
        self.func = None
        self.node = None
        self.globals = module.__dict__
        self.owner = None
        self.imports: dict = {}
        self.assignments: dict = {}
        self.params: set[str] = set()


class _Scan:
    """The state of one scan over a function body or over a module's top-level statements."""

    def __init__(self, ctx, path: str, rel: str, qual: str, facts: dict, root: ast.AST, func, module_level: bool):
        """Index the parents of ``root`` once, and the names of the functions defined inside it."""
        self.ctx = ctx
        self.path = path
        self.rel = rel
        self.qual = qual
        self.facts = facts
        self.root = root
        self.func = func
        self.module_level = module_level
        self.guards: list[tuple[ast.AST, bool]] = []
        self.depth = 0
        self.guard_lookups: set[int] = set()
        self.import_handlers: list[list[str] | None] = []
        self.parents = {child: parent for parent in ast.walk(root) for child in ast.iter_child_nodes(parent)}
        self.nested = {
            n.name for n in ast.walk(root) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n is not root
        }


class _GateRecorder:
    """Records, for every function the walk reaches, the sites and holes the membership accounting needs.

    A SITE is a place where a test can skip, xfail or probe for a cluster capability: an outcome call (``pytest.skip``,
    ``pytest.importorskip``, ``pytest.xfail`` or a raise of ``Skipped``), a module-level outcome call, the static
    construction of a skip, skipif or xfail mark, or a launch or probe of a capability token. Each is found by the
    walk's own resolver, so an alias is found by the object it names. A HOLE is a path the walk cannot follow: a call
    whose callee does not resolve, a value call, a ``getfixturevalue`` whose argument is not a literal, and a call
    that resolves outside the walk's scope. This class records the facts; the verdicts live in
    ``tests/_cluster_membership.py``.
    """

    def __init__(self, graph: _CallGraph):
        """Bind to the graph whose resolver and scope the recording uses."""
        import shutil

        self.graph = graph
        self._cache: dict[object, dict] = {}
        self._callee_objs: dict[object, list] = {}
        self._value_ref_objs: dict[object, list] = {}
        self._sources: dict[str, str] = {}
        self._outcomes = (
            (pytest.skip, "pytest.skip"),
            (pytest.importorskip, "pytest.importorskip"),
            (pytest.xfail, "pytest.xfail"),
        )
        self._which = shutil.which

    # -- keys and text ------------------------------------------------------------------------

    def function_key(self, func) -> str:
        """``path::qualname`` of ``func``, ``path`` relative to the repository root."""
        return f"{self.graph.relative(func.__code__.co_filename)}::{func.__qualname__}"

    def _source(self, path: str) -> str:
        """The text of ``path``, read once."""
        if path not in self._sources:
            self._sources[path] = Path(path).read_text(encoding="utf-8")
        return self._sources[path]

    def _segment(self, path: str, node: ast.AST) -> str:
        """The source text of ``node`` with its whitespace collapsed, at most 600 characters."""
        return " ".join((ast.get_source_segment(self._source(path), node) or "").split())[:600]

    def all_facts(self) -> list[dict]:
        """The facts of every function recorded so far."""
        return list(self._cache.values())

    # -- names --------------------------------------------------------------------------------

    def _base_name(self, name: str, ctx) -> str:
        """The dotted identity of the object ``name`` is bound to, or a ``<local>`` / ``<name>`` marker."""
        if name in ctx.params or name in ("self", "cls"):
            return f"<local>.{name}"
        obj = self.graph.resolve(ast.Name(id=name, ctx=ast.Load()), ctx)
        if inspect.ismodule(obj):
            return obj.__name__
        if obj is os.environ:
            return "os.environ"
        if obj is None:
            return f"<name>.{name}"
        module, qualname = getattr(obj, "__module__", None), getattr(obj, "__qualname__", None)
        return f"{module}.{qualname}" if module and qualname else f"<name>.{name}"

    def norm(self, expr: ast.AST, ctx) -> str:
        """``expr`` as a dotted name whose root is resolved: ``os.getenv`` however it was imported."""
        attrs: list[str] = []
        cur = expr
        while isinstance(cur, ast.Attribute):
            attrs.append(cur.attr)
            cur = cur.value
        attrs.reverse()
        base = self._base_name(cur.id, ctx) if isinstance(cur, ast.Name) else "<expr>"
        return ".".join([base, *attrs])

    @staticmethod
    def _chain(expr: ast.AST) -> list[str]:
        """The attribute and name parts of a call target from its root: ``mock.patch.object`` is three parts."""
        parts: list[str] = []
        cur = expr
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return parts[::-1]

    def _top_module(self, expr: ast.AST, obj, ctx) -> str | None:
        """The top-level module an out-of-scope object comes from, or None when it is in scope or unknown."""
        cur = expr
        while isinstance(cur, ast.Attribute):
            cur = cur.value
        root = self.graph.resolve(cur, ctx) if isinstance(cur, ast.Name) else None
        target = root if inspect.ismodule(root) else obj
        try:
            located = inspect.getfile(inspect.unwrap(getattr(target, "__func__", target)))
        except (TypeError, OSError):
            located = None
        if located is not None and self.graph.in_scope(located):
            return None
        name = target.__name__ if inspect.ismodule(target) else getattr(target, "__module__", None)
        return str(name).split(".")[0] if name else None

    # -- expression facts ---------------------------------------------------------------------

    def _expr_facts(self, expr: ast.AST, ctx, path: str) -> dict:
        """What a guard expression calls, reads, looks up in the environment and probes on the file system."""
        inner = {id(sub.value) for sub in ast.walk(expr) if isinstance(sub, ast.Attribute)}
        calls, reads, env, literals, probes, specs = set(), set(), set(), set(), [], set()
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Call):
                name = self.norm(sub.func, ctx)
                calls.add(name)
                first = sub.args[0] if sub.args else None
                literal = first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None
                if name in ("os.getenv", "os.environ.get") and literal:
                    env.add(literal)
                if name.endswith("find_spec") and literal:
                    specs.add(literal)
                if name.rsplit(".", 1)[-1] in _FS_PROBES:
                    probes.append(
                        {
                            "text": self._segment(path, sub),
                            "literals": [
                                c.value
                                for c in ast.walk(sub)
                                if isinstance(c, ast.Constant) and isinstance(c.value, str)
                            ],
                        }
                    )
            elif isinstance(sub, ast.Subscript):
                key = sub.slice
                if self.norm(sub.value, ctx) == "os.environ" and isinstance(key, ast.Constant):
                    env.add(str(key.value))
            elif isinstance(sub, ast.Compare):
                for op, other in zip(sub.ops, sub.comparators, strict=True):
                    left = sub.left
                    if (
                        isinstance(op, (ast.In, ast.NotIn))
                        and self.norm(other, ctx) == "os.environ"
                        and isinstance(left, ast.Constant)
                        and isinstance(left.value, str)
                    ):
                        env.add(left.value)
            elif isinstance(sub, (ast.Attribute, ast.Name)) and id(sub) not in inner and isinstance(sub.ctx, ast.Load):
                reads.add(self.norm(sub, ctx))
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                literals.add(sub.value)
        return {
            "calls": sorted(calls),
            "reads": sorted(reads),
            "env": sorted(env),
            "literals": sorted(literals),
            "fs": probes,
            "find_spec": sorted(specs),
        }

    def _has_exit(self, nodes: list[ast.AST], ctx) -> bool:
        """True when ``nodes`` hold a raise or a ``pytest.skip``, ``importorskip`` or ``xfail`` call."""
        for stmt in nodes:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Raise):
                    return True
                if isinstance(sub, ast.Call) and any(self.graph.resolve(sub.func, ctx) is o for o, _ in self._outcomes):
                    return True
        return False

    def _guard(self, test: ast.AST, orelse: bool, st: _Scan, exits: bool = False) -> dict:
        """One enclosing guard: its source, its facts, whether the site sits in its else branch, and whether the
        other branch holds an outcome call or a raise."""
        return {
            "expr": self._segment(st.path, test),
            "orelse": orelse,
            "other_branch_exits": exits,
            **self._expr_facts(test, st.ctx, st.path),
        }

    def _site(self, st: _Scan, kind: str, callee: str, node: ast.AST, **extra) -> dict:
        """Record one site with the guards that enclose it."""
        site = {
            "kind": kind,
            "file": st.rel,
            "qualname": st.qual,
            "callee": callee,
            "line": node.lineno,
            "col": node.col_offset,
            "quote": self.graph._line(st.path, node.lineno),
            "text": self._segment(st.path, node),
            "guards": [self._guard(test, orelse, st, exits) for test, orelse, exits in st.guards],
            "depth": st.depth,
            **extra,
        }
        st.facts["sites"].append(site)
        return site

    # -- the scan -----------------------------------------------------------------------------

    def facts(self, func) -> dict:
        """The gate facts of one function's own body, cached."""
        if func in self._cache:
            return self._cache[func]
        code = func.__code__
        rel = self.graph.relative(code.co_filename)
        out = {
            "key": self.function_key(func),
            "file": rel,
            "qualname": func.__qualname__,
            "sites": [],
            "callees": [],
            "fixture_refs": [],
            "unresolved": {},
            "value_calls": [],
            "value_refs": {"functions": [], "outside": []},
            "outside_calls": [],
            "patches": [],
        }
        self._cache[func] = out
        self._callee_objs[func] = []
        self._value_ref_objs[func] = []
        ctx = self.graph._context(func)
        if ctx is not None:
            st = _Scan(ctx, code.co_filename, rel, func.__qualname__, out, ctx.node, func, False)
            self._scan(ctx.node, st)
        self._finish(out)
        return out

    def module_facts(self, module, path: str) -> dict:
        """The sites among a test file's top-level statements, its class bodies and class decorators."""
        rel = self.graph.relative(path)
        out = {
            "key": f"{rel}::<module>",
            "file": rel,
            "qualname": "<module>",
            "sites": [],
            "callees": [],
            "fixture_refs": [],
            "unresolved": {},
            "value_calls": [],
            "value_refs": {"functions": [], "outside": []},
            "outside_calls": [],
            "patches": [],
        }
        tree = ast.parse(self._source(path))
        st = _Scan(_ModuleContext(module), path, rel, "<module>", out, tree, None, True)
        for stmt in tree.body:
            self._scan(stmt, st)
        self._finish(out)
        return out

    @staticmethod
    def _finish(out: dict) -> None:
        """Number the sites per (function, callee) in source order and make the lists unique and sorted."""
        counts: dict[tuple[str, str], int] = {}
        for site in sorted(out["sites"], key=lambda s: (s["line"], s["col"])):
            slot = (site["qualname"], site["callee"])
            counts[slot] = counts.get(slot, 0) + 1
            site["ordinal"] = counts[slot]
            site["key"] = f"{site['file']}::{site['qualname']}::{site['callee']}#{site['ordinal']}"
        out["callees"] = sorted(set(out["callees"]))
        out["value_refs"] = {key: sorted(set(values)) for key, values in out["value_refs"].items()}

    def _scan(self, node: ast.AST, st: _Scan) -> None:
        """Walk ``node``, keeping the enclosing guards, and record what each call, raise and mark means."""
        if st.module_level and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if st.module_level and isinstance(node, ast.ClassDef):
            outer = st.qual
            st.qual = node.name if outer == "<module>" else f"{outer}.{node.name}"
            for child in [*node.decorator_list, *node.body]:
                self._scan(child, st)
            st.qual = outer
            return
        if isinstance(node, (ast.If, ast.IfExp)):
            st.guard_lookups |= {
                id(sub)
                for sub in ast.walk(node.test)
                if isinstance(sub, ast.Call) and self.graph.resolve(sub.func, st.ctx) is self._which
            }
            self._scan(node.test, st)
            for orelse, branch, other in ((False, node.body, node.orelse), (True, node.orelse, node.body)):
                exits = self._has_exit(other if isinstance(other, list) else [other], st.ctx)
                st.guards.append((node.test, orelse, exits))
                st.depth += 1
                for child in branch if isinstance(branch, list) else [branch]:
                    self._scan(child, st)
                st.depth -= 1
                st.guards.pop()
            return
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            st.depth += 1
            for child in ast.iter_child_nodes(node):
                self._scan(child, st)
            st.depth -= 1
            return
        if isinstance(node, ast.Try):
            for child in node.body:
                self._scan(child, st)
            imported = [
                alias.name
                for stmt in node.body
                for sub in ast.walk(stmt)
                if isinstance(sub, ast.Import)
                for alias in sub.names
            ] + [sub.module or "" for stmt in node.body for sub in ast.walk(stmt) if isinstance(sub, ast.ImportFrom)]
            for handler in node.handlers:
                catches = [self.graph.resolve(t, st.ctx) for t in _handler_types(handler)]
                is_import = any(
                    isinstance(o, type) and (o is ImportError or issubclass(o, ImportError)) for o in catches
                )
                st.import_handlers.append(imported if is_import else None)
                st.depth += 1
                for child in handler.body:
                    self._scan(child, st)
                st.depth -= 1
                st.import_handlers.pop()
            for child in [*node.orelse, *node.finalbody]:
                self._scan(child, st)
            return
        if isinstance(node, ast.Call):
            self._on_call(node, st)
        elif isinstance(node, ast.Raise):
            self._on_raise(node, st)
        elif isinstance(node, ast.Attribute):
            if node.attr in _MARK_NAMES and self.graph.resolve(node.value, st.ctx) is pytest.mark:
                self._on_mark(node, st)
            self._on_value_ref(node, st)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            self._on_value_ref(node, st)
        for child in ast.iter_child_nodes(node):
            self._scan(child, st)

    def _on_raise(self, node: ast.Raise, st: _Scan) -> None:
        """A raise of ``Skipped`` (``pytest.skip.Exception`` included) is an outcome site."""
        if node.exc is None:
            return
        target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
        found = self.graph.resolve(target, st.ctx) is Skipped or (
            isinstance(target, ast.Attribute)
            and target.attr == "Exception"
            and self.graph.resolve(target.value, st.ctx) is pytest.skip
        )
        if found:
            self._site(st, "outcome", "raise Skipped", node, handler_imports=self._handler_imports(st))

    @staticmethod
    def _handler_imports(st: _Scan) -> list[str] | None:
        """The modules the guarded ``try`` body imports, when the innermost handler catches ``ImportError``."""
        return st.import_handlers[-1] if st.import_handlers else None

    def _on_mark(self, attr: ast.Attribute, st: _Scan) -> None:
        """A skip, skipif or xfail mark construction: its reason, its condition, and whether it is added at run time."""
        parent = st.parents.get(attr)
        call = parent if isinstance(parent, ast.Call) and parent.func is attr else None
        reason = None
        condition = None
        if call is not None:
            for keyword in call.keywords:
                if keyword.arg == "reason" and isinstance(keyword.value, ast.Constant):
                    reason = str(keyword.value.value)
            first = call.args[0] if call.args else None
            if attr.attr == "skip" and reason is None and isinstance(first, ast.Constant):
                reason = str(first.value)
            if attr.attr in ("skipif", "xfail") and first is not None:
                if not (isinstance(first, ast.Constant) and isinstance(first.value, str) and attr.attr == "xfail"):
                    condition = first
        cur, runtime = attr, False
        while cur in st.parents:
            cur = st.parents[cur]
            if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute) and cur.func.attr == "add_marker":
                runtime = True
        site = self._site(st, "mark", f"pytest.mark.{attr.attr}", call or attr, reason=reason or "", runtime=runtime)
        if condition is not None:
            site["guards"].append(self._guard(condition, False, st))

    def _on_value_ref(self, node: ast.AST, st: _Scan) -> None:
        """A callable referenced as a value (passed or stored, not called) is recorded by what it is."""
        parent = st.parents.get(node)
        if isinstance(parent, ast.Call) and parent.func is node:
            return
        if isinstance(parent, ast.Attribute) and parent.value is node:
            return
        if isinstance(node, ast.Name) and (node.id in st.ctx.params or node.id in ("self", "cls")):
            return
        obj = self.graph.resolve(node, st.ctx)
        if obj is None or inspect.ismodule(obj) or not callable(obj):
            return
        target = self.graph._followable(obj)
        if target is not None:
            st.facts["value_refs"]["functions"].append(self.function_key(target))
            if st.func is not None:
                self._value_ref_objs[st.func].append(target)
            return
        module = self._top_module(node, obj, st.ctx)
        if module:
            st.facts["value_refs"]["outside"].append(module)

    def _on_call(self, call: ast.Call, st: _Scan) -> None:
        """Classify one call: an outcome, a fixture fetch, a patch, a launch, a followable callee or a hole."""
        graph, ctx, callee = self.graph, st.ctx, call.func
        where = f"{st.rel}:{call.lineno}"
        obj = graph.resolve(callee, ctx)
        for outcome, label in self._outcomes:
            if obj is outcome:
                extra: dict = {"handler_imports": self._handler_imports(st)}
                first = call.args[0] if call.args else None
                if label == "pytest.importorskip" and isinstance(first, ast.Constant) and isinstance(first.value, str):
                    extra["import_module"] = first.value
                self._site(st, "module" if st.module_level else "outcome", label, call, **extra)
                return
        if isinstance(callee, ast.Attribute) and callee.attr == "getfixturevalue":
            st.facts["fixture_refs"].append(self._fixture_ref(call, st, where))
            return
        if self._patch(call, st, where):
            return
        launch = graph._is_process_launch(callee, ctx) or getattr(obj, "__module__", None) == "subprocess"
        if launch or obj is self._which:
            tokens: list[str] = []
            for arg in [*call.args, *(kw.value for kw in call.keywords)]:
                graph._collect(arg, ctx, tokens, set(), 0, set())
            matched = sorted(
                {os.path.basename(part) for tok in tokens for part in str(tok).split()} & CAPABILITY_TOKENS
            )
            if matched:
                if obj is self._which and id(call) in st.guard_lookups:
                    return  # a lookup that decides an if is that if's guard, not a site of its own
                self._site(st, "launch", self.norm(callee, ctx), call, tokens=matched)
                return
        if st.func is None:
            return
        target = graph._followable(obj)
        if target is not None:
            st.facts["callees"].append(self.function_key(target))
            self._callee_objs[st.func].append(target)
            return
        if obj is None:
            self._unresolved(call, st, where)
            return
        module = self._top_module(callee, obj, ctx)
        if module:
            name = callee.attr if isinstance(callee, ast.Attribute) else getattr(callee, "id", "")
            st.facts["outside_calls"].append({"where": where, "module": module, "name": name})

    def _unresolved(self, call: ast.Call, st: _Scan, where: str) -> None:
        """A call whose callee does not resolve: by called name, or as a value call when the callee is a value."""
        callee, ctx = call.func, st.ctx
        if isinstance(callee, ast.Attribute):
            st.facts["unresolved"].setdefault(callee.attr, []).append(call.lineno)
            return
        if not isinstance(callee, ast.Name):
            kind = _VALUE_CALL_KINDS.get(type(callee), "other")
            st.facts["value_calls"].append({"where": where, "kind": kind, "text": self._segment(st.path, call)})
            return
        name = callee.id
        if name in st.nested:
            return
        if name in ctx.params:
            kind, members = "parameter", None
        elif hasattr(builtins, name) and name not in ctx.assignments:
            st.facts["unresolved"].setdefault(name, []).append(call.lineno)
            return
        else:
            members = self._local_members(name, st)
            kind = "local"
            if members is not None:
                for member in members:
                    st.facts["callees"].append(self.function_key(member))
                    self._callee_objs[st.func].append(member)
        st.facts["value_calls"].append(
            {
                "where": where,
                "kind": kind,
                "text": self._segment(st.path, call),
                "domain": None if members is None else sorted(self.function_key(m) for m in members),
            }
        )

    def _local_members(self, name: str, st: _Scan) -> list | None:
        """The functions a local name is bound to by literal collections in this function, or None when unbounded."""
        bindings = self._bindings(name, st)
        members: list = []
        if not bindings:
            return None
        for rhs in bindings:
            literal = _collection_literal(rhs)
            elements = list(ast.iter_child_nodes(literal)) if literal is not None else [rhs]
            if literal is not None and isinstance(literal, ast.Dict):
                elements = [v for v in literal.values if v is not None]
            for element in elements:
                found = self.graph._followable(self.graph.resolve(element, st.ctx))
                if found is None:
                    return None
                members.append(found)
        return members

    @staticmethod
    def _bindings(name: str, st: _Scan) -> list[ast.AST]:
        """Every expression bound to ``name`` in the scanned function: assignments and the iterables of for loops."""
        found = list(st.ctx.assignments.get(name, []))
        for sub in ast.walk(st.root):
            if isinstance(sub, (ast.For, ast.AsyncFor)) and isinstance(sub.target, ast.Name) and sub.target.id == name:
                found.append(sub.iter)
            elif isinstance(sub, ast.comprehension) and isinstance(sub.target, ast.Name) and sub.target.id == name:
                found.append(sub.iter)
        return found

    def _literal_domain(self, expr: ast.AST, st: _Scan) -> list[str] | None:
        """The strings a computed fixture name can take when it is bound from literals in this function, else None."""
        if not isinstance(expr, ast.Name) or st.module_level:
            return None
        name = expr.id
        if name in st.ctx.params:
            for decorator in getattr(st.root, "decorator_list", []):
                if isinstance(decorator, ast.Call) and getattr(decorator.func, "attr", "") == "parametrize":
                    names = decorator.args[0] if decorator.args else None
                    values = decorator.args[1] if len(decorator.args) > 1 else None
                    if (
                        isinstance(names, ast.Constant)
                        and isinstance(names.value, str)
                        and name in [n.strip() for n in names.value.split(",")]
                        and isinstance(values, (ast.List, ast.Tuple))
                        and names.value.strip() == name
                    ):
                        strings = [
                            e.value for e in values.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)
                        ]
                        if len(strings) == len(values.elts):
                            return sorted(set(strings))
            return None
        bindings = self._bindings(name, st)
        if not bindings:
            return None
        strings: list[str] = []
        for rhs in bindings:
            literal = _collection_literal(rhs)
            if literal is None and not (isinstance(rhs, ast.Constant) and isinstance(rhs.value, str)):
                return None
            scope = literal if literal is not None else rhs
            strings.extend(c.value for c in ast.walk(scope) if isinstance(c, ast.Constant) and isinstance(c.value, str))
        return sorted(set(strings)) if strings else None

    def _fixture_ref(self, call: ast.Call, st: _Scan, where: str) -> dict:
        """One ``getfixturevalue`` call: its literal argument, or the literal domain of a computed one."""
        arg = call.args[0] if call.args else next((kw.value for kw in call.keywords if kw.arg == "argname"), None)
        literal = arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else None
        return {
            "where": where,
            "line": call.lineno,
            "literal": literal,
            "domain": None if literal is not None or arg is None else self._literal_domain(arg, st),
            "text": self._segment(st.path, call),
        }

    # -- patches ------------------------------------------------------------------------------

    def _patch(self, call: ast.Call, st: _Scan, where: str) -> bool:
        """Record a ``monkeypatch.setattr``, ``mock.patch`` or ``patch.object`` call with what it replaces."""
        parts = self._chain(call.func)
        if not parts:
            return False
        if parts[-2:] == ["patch", "object"]:
            kind = "object"
        elif parts[-1] == "patch" and len(parts) >= 1:
            kind = "patch"
        elif parts[-1] == "setattr" and len(parts) >= 2 and call.args:
            kind = "setattr"
        else:
            return False
        targets: list[str] = []
        texts: list[str] = []
        dotted = None
        first = call.args[0] if call.args else None
        if kind in ("patch", "setattr") and isinstance(first, ast.Constant) and isinstance(first.value, str):
            dotted = first.value
        elif kind in ("object", "setattr") and len(call.args) >= 2:
            attr = call.args[1]
            if isinstance(attr, ast.Constant) and isinstance(attr.value, str):
                base = self.norm(first, st.ctx)
                dotted = f"{base}.{attr.value}"
                found = getattr(self.graph.resolve(first, st.ctx), attr.value, None)
                function = self.graph._followable(found)
                if function is not None:
                    targets.append(self.function_key(function))
        if dotted is not None:
            texts.append(dotted)
            function = self.graph._followable(_import_dotted(dotted))
            if function is not None:
                targets.append(self.function_key(function))
        st.facts["patches"].append(
            {
                "where": where,
                "unconditional": st.depth == 0,
                "targets": sorted(set(targets)),
                "texts": texts,
                "text": self._segment(st.path, call),
            }
        )
        return True

    # -- one item -----------------------------------------------------------------------------

    def describe_item(self, item, roots: list) -> dict:
        """The gate roots of one item, its callspec values, its collected marks and its source file.

        The roots are the walk's own roots plus the fixtures a literal ``getfixturevalue`` or a literal domain adds,
        each with its own fixture arguments, because a fetched fixture is part of what the test runs.
        """
        queue = list(roots)
        seen: set = set()
        added = set(item.fixturenames)
        extras: list = []
        while queue:
            function = queue.pop()
            if function in seen:
                continue
            seen.add(function)
            record = self.facts(function)
            queue.extend(self._callee_objs[function])
            queue.extend(self._value_ref_objs[function])  # facts only: a value reference is not a call edge
            for ref in record["fixture_refs"]:
                for name in [ref["literal"]] if ref["literal"] else list(ref["domain"] or []):
                    for extra in self._fixture_functions(item, name, added):
                        extras.append(extra)
                        queue.append(extra)
        callspec = getattr(item, "callspec", None)
        params = {k: v for k, v in (getattr(callspec, "params", None) or {}).items() if isinstance(v, _SIMPLE_TYPES)}
        marks = []
        for mark in item.iter_markers():
            if mark.name in _MARK_NAMES:
                reason = mark.kwargs.get("reason")
                if reason is None and mark.name == "skip" and mark.args and isinstance(mark.args[0], str):
                    reason = mark.args[0]
                marks.append({"name": mark.name, "reason": reason if isinstance(reason, str) else ""})
        path = getattr(item, "path", None)
        return {
            "roots": sorted({self.function_key(f) for f in [*roots, *extras]}),
            "params": params,
            "marks": marks,
            "file": self.graph.relative(str(path)) if path is not None else None,
        }

    def _fixture_functions(self, item, name: str, added: set[str]) -> list:
        """The functions of the fixture ``name`` and of the fixtures it requests, when ``item`` can see it."""
        manager = getattr(getattr(item, "session", None), "_fixturemanager", None)
        if manager is None or name in added:
            return []
        try:
            definitions = manager.getfixturedefs(name, item)
        except Exception:  # noqa: BLE001 -- a name the manager cannot answer for names no fixture
            definitions = None
        if not definitions:
            return []
        added.add(name)
        found: list = []
        for definition in definitions:
            function = self.graph._followable(definition.func)
            if function is not None:
                found.append(function)
            for argument in getattr(definition, "argnames", ()):
                found.extend(self._fixture_functions(item, argument, added))
        return found


def _handler_types(handler: ast.ExceptHandler) -> list[ast.AST]:
    """The exception type expressions an ``except`` clause names: none for a bare clause, each of a tuple."""
    if handler.type is None:
        return []
    return list(handler.type.elts) if isinstance(handler.type, ast.Tuple) else [handler.type]


def _collection_literal(expr: ast.AST) -> ast.AST | None:
    """The first tuple, list, set or dict literal in ``expr``, or None."""
    return next((n for n in ast.walk(expr) if isinstance(n, (ast.Tuple, ast.List, ast.Set, ast.Dict))), None)


def _import_dotted(dotted: str):
    """The object a dotted path names (module, then attributes), or None when it does not import."""
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except Exception:  # noqa: BLE001 -- a prefix that does not import is simply not the module
            continue
        for part in parts[cut:]:
            obj = getattr(obj, part, None)
            if obj is None:
                return None
        return obj
    return None


def _case_key(values: tuple) -> str:
    """A digest of the repr of the values one parameter row binds; the same objects give the same digest."""
    try:
        text = repr(values)
    except Exception:  # noqa: BLE001 -- an unrepresentable value still has a stable type name
        text = f"<unrepresentable {[type(v).__name__ for v in values]}>"
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:12]


def _row_values(row, width: int) -> tuple:
    """The values one ``parametrize`` row binds: a ``pytest.param`` unwrapped, a lone value wrapped, a tuple as is."""
    if isinstance(row, ParameterSet):
        return tuple(row.values)
    return (row,) if width == 1 else tuple(row)


class _Recorder:
    """A pytest plugin for the child process: records every collected item, its generation and any deselection.

    Besides the nodes, the report carries what the cluster-only membership accounting needs from the same single
    collection: every skipped or failed collector, every item as pytest generated it (before ``modifyitems``), the
    deselected ids, each test function's declared generation domain as snapshotted by an outermost hook wrapper before
    any other implementation runs, the hook implementations that could rewrite that generation, the gate facts of
    every walked function and the sites among each collected module's top-level statements.
    """

    def __init__(self, out_path: str, tests_dir: str | None = None, repo_root: str | None = None):
        """Remember where to write the report, and the tree under it (default: this repository's ``tests/``)."""
        self.out_path = out_path
        self.tests_dir = Path(tests_dir).resolve() if tests_dir else _TESTS_DIR
        self.repo_root = Path(repo_root).resolve() if repo_root else _REPO_ROOT
        self.deselected = 0
        self.deselected_ids: list[str] = []
        self.collect_reports: list[dict] = []
        self.generated: list[dict] = []
        self.domains: dict[str, dict] = {}

    def pytest_deselected(self, items):
        """Count items the child's own options or ini dropped, so the parent can refuse a narrowed run."""
        self.deselected += len(items)
        self.deselected_ids.extend(item.nodeid for item in items)

    def pytest_collectreport(self, report):
        """Record every collector that was skipped or failed: its tests are absent from the population."""
        if report.outcome in ("skipped", "failed"):
            reason = str(report.longrepr).strip().splitlines()
            self.collect_reports.append(
                {"id": report.nodeid, "outcome": report.outcome, "reason": reason[-1] if reason else ""}
            )

    def pytest_itemcollected(self, item):
        """Record each item as pytest generates it, before any ``modifyitems`` hook removes or reorders it.

        The item's joint case is its parameter value per declared group, as a digest of each value's repr: pytest's
        ``callspec.indices`` holds a direct argument's position among the generated items, not its position in its own
        axis, so a case is identified by what it binds and compared with the rows the snapshot recorded.
        """
        callspec = getattr(item, "callspec", None)
        parent = getattr(item, "parent", None)
        key = f"{parent.nodeid}::{getattr(item, 'originalname', item.name)}" if parent is not None else item.nodeid
        params = dict(getattr(callspec, "params", None) or {})
        groups = self.domains.get(key, {}).get("groups", [])
        case = [
            _case_key(tuple(params[name] for name in group["names"]))
            if all(n in params for n in group["names"])
            else None
            for group in groups
        ]
        self.generated.append({"id": item.nodeid, "key": key, "params": sorted(params), "case": case})

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_pycollect_makeitem(self, collector, name, obj):
        """Snapshot a test function's generation domain before any other implementation can rewrite it."""
        self._snapshot(collector, name, obj)
        return (yield)

    def _snapshot(self, collector, name, obj) -> None:
        """One group per parametrize mark (its argument names, one axis) and per parametrized fixture."""
        func = getattr(obj, "__func__", obj)
        if not (inspect.isfunction(func) and collector.funcnamefilter(name)):
            return
        key = f"{collector.nodeid}::{name}"
        if key in self.domains:
            return
        raw = getattr(func, "pytestmark", [])
        marks = [getattr(m, "mark", m) for m in (raw if isinstance(raw, list) else [raw])]
        marks += list(collector.iter_markers(name="parametrize"))
        groups: list[dict] = []
        error = None
        for mark in marks:
            if getattr(mark, "name", None) != "parametrize":
                continue
            names = mark.args[0] if mark.args else mark.kwargs.get("argnames")
            values = mark.args[1] if len(mark.args) > 1 else mark.kwargs.get("argvalues")
            if isinstance(names, str):
                names = [n.strip() for n in names.split(",") if n.strip()]
            names = list(names or [])
            countable = hasattr(values, "__len__")
            groups.append(
                {
                    "kind": "mark",
                    "names": names,
                    "count": len(values) if countable else None,
                    "rows": [_case_key(_row_values(row, len(names))) for row in values] if countable else [],
                }
            )
        try:
            cls = collector.obj if isinstance(collector, pytest.Class) else None
            info = collector.session._fixturemanager.getfixtureinfo(node=collector, func=func, cls=cls)
            marked = {n for g in groups for n in g["names"]}
            for argname in info.names_closure:
                definitions = info.name2fixturedefs.get(argname)
                if definitions and definitions[-1].params is not None and argname not in marked:
                    params = list(definitions[-1].params)
                    rows = [_case_key(_row_values(p, 1)) for p in params]
                    groups.append({"kind": "fixture", "names": [argname], "count": len(params), "rows": rows})
        except Exception as exc:  # noqa: BLE001 -- recorded: a domain that cannot be read is unproven, not empty
            error = f"{type(exc).__name__}: {exc}"
        self.domains[key] = {"groups": groups, "error": error}

    def _foreign_wrappers(self, config) -> list[dict]:
        """Hook wrappers declared ``tryfirst`` on the two generation hooks that neither pytest nor this plugin owns."""
        found = []
        for hook_name in ("pytest_pycollect_makeitem", "pytest_generate_tests"):
            for impl in getattr(config.pluginmanager.hook, hook_name).get_hookimpls():
                if impl.plugin is self:
                    continue
                owner = getattr(impl.plugin, "__name__", type(impl.plugin).__module__)
                if (
                    impl.tryfirst
                    and (impl.wrapper or impl.hookwrapper)
                    and str(owner).split(".")[0]
                    not in (
                        "_pytest",
                        "pytest",
                    )
                ):
                    found.append({"hook": hook_name, "plugin": str(impl.plugin_name)})
        return found

    def pytest_collection_finish(self, session):
        """Describe every item after all `pytest_collection_modifyitems` hooks (the `compile_tier` mark) ran."""
        own = self.tests_dir != _TESTS_DIR or self.repo_root != _REPO_ROOT
        graph = _CallGraph(
            scope_roots=(self.tests_dir,) if own else None,
            repo_root=self.repo_root,
        )
        nodes = [graph.describe(item, gate=True) for item in session.items]
        modules: dict[str, list[dict]] = {}
        for item in session.items:
            module = getattr(item, "module", None)
            path = str(getattr(item, "path", ""))
            rel = graph.relative(path)
            if module is not None and path and rel not in modules and path.endswith(".py"):
                modules[rel] = graph.gates.module_facts(module, path)["sites"]
        report = {
            "nodes": nodes,
            "deselected": self.deselected,
            "deselected_ids": sorted(set(self.deselected_ids)),
            "collect_reports": self.collect_reports,
            "generated": self.generated,
            "domains": self.domains,
            "foreign_wrappers": self._foreign_wrappers(session.config),
            "functions": {facts["key"]: facts for facts in graph.gates.all_facts()},
            "modules": modules,
            "capability_tokens": sorted(CAPABILITY_TOKENS),
            "repo_root": str(self.repo_root),
            "tests_dir": graph.relative(str(self.tests_dir)),
        }
        Path(self.out_path).write_text(json.dumps(report), encoding="utf-8")


def run_child(out_path: str, tests_dir: str | None = None, repo_root: str | None = None) -> int:
    """Collect ``tests/`` (or a synthetic tree) in this process with `_Recorder` attached; return pytest's exit code."""
    target = str(Path(tests_dir).resolve()) if tests_dir else str(_TESTS_DIR)
    return int(
        pytest.main(
            ["--collect-only", "-q", "-p", "no:cacheprovider", target],
            plugins=[_Recorder(out_path, tests_dir, repo_root)],
        )
    )


_CHILD_SNIPPET = "import sys; from tests.test_build_request_census import run_child; sys.exit(run_child(*sys.argv[1:]))"


def _child_environment() -> dict[str, str]:
    """The environment the collecting child starts with: no pytest options, no xdist state, no compile venue."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("PYTEST_ADDOPTS", "PYTEST_CURRENT_TEST") and not key.startswith("PYTEST_XDIST")
    }
    env.pop("HHEMT_COMPILE_VENUE", None)
    # tests/test_model_defects.py builds a skipif reason from this path (default: under the user's home), and the
    # membership evidence matches a collected reason by its text, so an unpinned path would make that reason differ per
    # machine. The pinned path names no clone; the collected marks are the same ones either way.
    env["HHEMT_TRITON_CLONE"] = "/nonexistent/triton-clone"
    return env


#: The collecting child's hang guard, in seconds. A full collection of ``tests/`` is import-bound and cost 841 s to more
#: than 900 s on Rivanna's shared filesystem on 2026-12-09, so the former literal 900 timed out three nodes that share
#: this child. 1800 is about twice the worst measured cost; a machine that collects slower sets the variable.
_COLLECT_TIMEOUT_S = int(os.environ.get("HHEMT_CENSUS_COLLECT_TIMEOUT_S", "1800"))


def run_collecting_child(out_path: Path) -> subprocess.CompletedProcess:
    """Run the collecting child over this repository's ``tests/`` and return the finished process, unasserted."""
    return subprocess.run(
        [sys.executable, "-c", _CHILD_SNIPPET, str(out_path)],
        cwd=_REPO_ROOT,
        env=_child_environment(),
        capture_output=True,
        text=True,
        timeout=_COLLECT_TIMEOUT_S,
    )


@functools.cache
def _collected_report_text() -> str:
    """The census child's report of this tree, as text, from one collection per pytest session.

    Four tests read the same collection of the same tree, and each collection costs the better part of a quarter hour
    on the cluster. A failed collection raises before ``functools.cache`` stores a value, so a failure is never cached.
    """
    with tempfile.TemporaryDirectory() as scratch:
        out_path = Path(scratch) / "census.json"
        proc = run_collecting_child(out_path)
        assert proc.returncode == 0 and out_path.exists(), (
            f"the collecting child exited {proc.returncode} and wrote {'a' if out_path.exists() else 'no'} report; "
            f"the census cannot run on a tree that does not collect.\n{(proc.stdout + proc.stderr)[-3000:]}"
        )
        return out_path.read_text(encoding="utf-8")


def _collect_in_child() -> dict:
    """The census child's report of this tree: a fresh dict each call, so no caller can change another's."""
    return json.loads(_collected_report_text())


def _is_golden_backed(fixture_names) -> bool:
    """True when a closure holds a golden-tree fixture and no compile fixture (a name containing ``_compiled``)."""
    names = list(fixture_names)
    return any(n in _GOLDEN_FIXTURES for n in names) and not any(_COMPILE_FIXTURE_MARK in n for n in names)


def _all_sites_are_excused(node: dict) -> bool:
    """True when every run-reaching call of ``node`` is a literal dry run, a `--help` call, or (for a golden-backed
    node) a re-derive call."""
    golden = node.get("golden", False)
    return all(site["dry"] or site["help"] or (golden and site["attr"] in _RE_DERIVE_ATTRS) for site in node["sites"])


def _is_completed_fixture(name: str) -> bool:
    """True when ``name`` is a fixture supplying an already-completed synthetic analysis tree.

    ``synthetic_multisim_completed`` and ``synthetic_sensitivity_completed`` are the session trees,
    and so are their ``_isolated`` clones, so one rule recognises both arms of the closure.
    """
    return name.startswith("synthetic_") and "_completed" in name


def _artifact_path() -> Path:
    """Where the machine artifact goes: the env override when set, else the gitignored pytest cache."""
    override = os.environ.get(_ARTIFACT_ENV)
    return Path(override) if override else _ARTIFACT_DEFAULT


def _unique_sites(nodes: list[dict]) -> list[dict]:
    """Every distinct run site across ``nodes``, keyed by kind and location, in a stable order.

    A fixture's site appears in the closure of every node consuming it, so counting closures
    would multiply one call by its consumers; the population is deduplicated here.
    """
    unique = {(site["kind"], site["where"]): site for node in nodes for site in node["sites"]}
    return [unique[key] for key in sorted(unique)]


def _disposition(node: dict, table: dict[str, _Excuse]) -> str:
    """How one run-reaching node is accounted for: coverage, an auto-excuse, a table row, or nothing."""
    if node["covered"]:
        return "covered"
    if node["skip"] or _all_sites_are_excused(node):
        return "auto-excused"
    return "table-excused" if node["id"] in table else "undispositioned"


def _rung_artifact(nodes: list[dict]) -> dict:
    """The ladder's rung 1 — every distinct ATTRIBUTE site, the files holding one, and the node count.

    The ladder row this block is published beside is "any actuator attribute, any receiver", so the
    population is attribute call sites. The walk also records command-line invocations, which reach a
    run only through a command whose callback does; those are the other site kind and counting them
    here would publish a population no ladder row defines, incomparable with the figure beside it.
    They stay in each node's own ``sites``, every site carrying its ``kind``.
    """
    sites = [site for site in _unique_sites(nodes) if site["kind"] == "attr"]
    files = sorted({site["where"].rsplit(":", 1)[0] for site in sites})
    attr_nodes = [{"id": n["id"]} for n in nodes if any(s["kind"] == "attr" for s in n["sites"])]
    return {
        "unit": "sites",
        "count": len(sites),
        "file_count": len(files),
        "node_count": len(attr_nodes),
        "nodes": attr_nodes,
        "files": files,
        "sites": sites,
    }


def _re_derive_artifact(nodes: list[dict], table: dict[str, _Excuse]) -> dict:
    """The re-derive population, and the triage delta the attribute widening creates.

    ``count``/``count_live`` are SITES, the unit the shape's figures use. ``delta`` is NODES,
    because a node is the unit a person adjudicates: one table row covers a whole node.
    """
    sites = [site for site in _unique_sites(nodes) if site["attr"] in _RE_DERIVE_ATTRS]
    live = [site for site in sites if not (site["dry"] or site["help"])]
    delta = [n for n in nodes if n["sites"] and all(s["attr"] in _RE_DERIVE_ATTRS for s in n["sites"])]
    return {
        "unit": "sites",
        "count": len(sites),
        "count_live": len(live),
        "live_predicate": "not (a literal dry_run=True, or a --help call)",
        "node_count": len([n for n in nodes if any(s["attr"] in _RE_DERIVE_ATTRS for s in n["sites"])]),
        "nodes": [
            {"id": n["id"], "completed_fixture": n["completed_fixture"], "disposition": _disposition(n, table)}
            for n in nodes
            if any(s["attr"] in _RE_DERIVE_ATTRS for s in n["sites"])
        ],
        "sites": sites,
        "delta": {
            "unit": "nodes",
            "count": len(delta),
            "undispositioned": len([n for n in delta if _disposition(n, table) == "undispositioned"]),
            "nodes": [{"id": n["id"], "disposition": _disposition(n, table)} for n in delta],
        },
    }


def _empty_tree_artifact(nodes: list[dict], table: dict[str, _Excuse]) -> dict:
    """The nodes whose closure supplies no analysis tree, each carrying its four excuse terms.

    ``count_actionable`` is the subset carrying NONE of them; every other member is already
    covered, skip-marked, a literal no-op, or in the excuse table, and so needs no conversion.
    """
    entries = [
        {
            "id": node["id"],
            "covered": node["covered"],
            "skip": node["skip"],
            "noop": _all_sites_are_excused(node),
            "table_excused": node["id"] in table,
            "sites": node["sites"],
            "fixtures": node.get("fixtures", []),
        }
        for node in nodes
        if node["tree"] == _TREE_EMPTY
    ]
    actionable = [e for e in entries if not (e["covered"] or e["skip"] or e["noop"] or e["table_excused"])]
    return {"unit": "nodes", "count": len(entries), "count_actionable": len(actionable), "nodes": entries}


def _unexcused_message(unexcused: list[dict], describe) -> str:
    """The failure text: a golden-backed node is told what a golden allows, never to request the compile."""
    golden = [n for n in unexcused if n.get("golden")]
    other = [n for n in unexcused if not n.get("golden")]
    parts = []
    if other:
        parts.append(
            f"{len(other)} test(s) reach a simulation workflow without requesting the build "
            f"(no compile_tier marker; add `usefixtures('tritonswmm_cpu_compiled')` or an excuse-table row):\n  "
            + "\n  ".join(describe(n) for n in other)
        )
    if golden:
        parts.append(
            f"{len(golden)} golden-backed test(s) reach a real run (`run`, `submit_workflow` or `test`). A golden "
            f"tree is finished and holds no solver build, so such a test may only reprocess or plan with a "
            f"literal dry_run=True; do not add a compile fixture to it. A test that really runs the solver "
            f"belongs in a separate test that requests the build:\n  " + "\n  ".join(describe(n) for n in golden)
        )
    return "\n".join(parts)


def _membership_failures(report: dict) -> list[str]:
    """The cluster-only membership verdict of the census child's one report (DR-2).

    Writes the verdict artifact and the verdict summary, and returns one line per violation or blocking unproven
    entry, none when the verdict certifies.
    """
    from tests import _cluster_membership as cm

    c_bytes = (_REPO_ROOT / cm.CATALOGUE_PATH).read_bytes()
    evidence_bytes = (_REPO_ROOT / cm.EVIDENCE_PATH).read_bytes()
    catalogue = cm.read_catalogue(c_bytes.decode("utf-8"), _REPO_ROOT)
    evidence = cm.read_evidence(evidence_bytes.decode("utf-8"))
    kept = _child_environment()
    identity = cm.environment_identity(
        _REPO_ROOT, ["python", "-c", _CHILD_SNIPPET, "<report>"], sorted(k for k in os.environ if k not in kept)
    )
    verdict = cm.compute_verdict(report, evidence, catalogue, _REPO_ROOT, 0, identity)
    artifact = cm.verdict_artifact(verdict, c_bytes, evidence_bytes)
    cm.write_verdict(artifact, _REPO_ROOT / cm.VERDICT_ARTIFACT)
    summary = cm.verdict_summary(artifact, identity["commit"], identity["tree"])
    cm.write_summary(summary, _REPO_ROOT / cm.SUMMARY_ARTIFACT)
    return [f"{e['kind']}: {e['id']}" for e in artifact["violations"] + artifact["unproven_blocking"]]


def test_every_run_reaching_test_requests_the_build(capsys):
    """Property: a test whose call graph reaches a workflow run requests the build, or is excused.

    Class: every collected test node in `tests/`, of any model, in any module, class method or
    parametrize id. Why it is required: on a warm cache a test that reaches a run without the
    build passes, so only a fresh checkout reveals the omission, and no other check in the suite
    reds on it. What kills it: a test that calls `.run()` and requests no build fixture, a
    stale excuse-table row, or a child collection narrowed by `-m`/`-k`/`PYTEST_ADDOPTS`. A
    second correct implementation under which it still passes: one that decides run-reaching
    from `--setup-plan` output or from a runtime guard on `.run()`, since only the failing and
    passing node sets are asserted, not how reachability is computed.
    """
    report = _collect_in_child()
    membership = _membership_failures(report)
    nodes = {node["id"]: node for node in report["nodes"]}
    assert _RE_DERIVE_ATTRS <= _RUN_ATTRS, "the re-derive attributes must be run-reaching attributes"
    bad_categories = [e.category for e in _EXCUSES if e.category not in _CATEGORIES]
    assert not bad_categories, f"excuse-table categories outside {sorted(_CATEGORIES)}: {bad_categories}"
    lost_quotes = [
        f"{e.source}: {e.quote}" for e in _EXCUSES if e.quote not in (_REPO_ROOT / e.source).read_text(encoding="utf-8")
    ]
    assert not lost_quotes, "excuse-table quotes no longer found in their source file:\n  " + "\n  ".join(lost_quotes)
    table = {node_id: entry for entry in _EXCUSES for node_id in entry.node_ids}

    reaching = [n for n in nodes.values() if n["sites"]]
    uncovered = [n for n in reaching if not n["covered"]]
    auto_excused = [n for n in uncovered if n["skip"] or _all_sites_are_excused(n)]
    unexcused = [n for n in uncovered if n not in auto_excused and n["id"] not in table]

    stale = []
    for node_id in table:
        node = nodes.get(node_id)
        if node is None:
            stale.append(f"{node_id}: no longer collects")
        elif not node["sites"]:
            stale.append(f"{node_id}: no longer reaches a run")
        elif node["covered"]:
            stale.append(f"{node_id}: is now covered by the compile_tier marker")

    artifact = {
        "schema": 1,
        "run_attributes": sorted(_RUN_ATTRS),
        "re_derive_attributes": sorted(_RE_DERIVE_ATTRS),
        "collected": len(nodes),
        "run_reaching": len(reaching),
        "rung_1": _rung_artifact(reaching),
        "re_derive": _re_derive_artifact(reaching, table),
        "empty_tree": _empty_tree_artifact(reaching, table),
        "tree_classes": {name: len([n for n in reaching if n["tree"] == name]) for name in _TREE_CLASSES},
        "tree_nodes": [
            {
                "id": n["id"],
                "tree": n["tree"],
                "completed_fixture": n["completed_fixture"],
                "evidence": n["tree_evidence"],
            }
            for n in reaching
        ],
    }
    artifact_path = _artifact_path()
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(artifact, indent=1), encoding="utf-8")

    with capsys.disabled():
        print(
            f"\nbuild-request census: collected={len(nodes)} run_reaching={len(reaching)} "
            f"covered={len(reaching) - len(uncovered)} auto_excused={len(auto_excused)} "
            f"table_excused={len([n for n in uncovered if n['id'] in table and n not in auto_excused])} "
            f"table_size={len(table)} unexcused={len(unexcused)} stale={len(stale)} "
            f"rung_1={artifact['rung_1']['count']}sites/{artifact['rung_1']['file_count']}files "
            f"re_derive={artifact['re_derive']['count']}/{artifact['re_derive']['count_live']}live "
            f"empty_tree={artifact['empty_tree']['count']}/{artifact['empty_tree']['count_actionable']}actionable "
            f"tree_classes={artifact['tree_classes']} artifact={artifact_path}"
        )

    missing = [key for key in ("rung_1", "re_derive", "empty_tree") if key not in artifact]
    assert not missing, f"the census artifact carries no {missing} block(s)"
    assert artifact["rung_1"]["count"] == len(artifact["rung_1"]["sites"])
    assert artifact["re_derive"]["count"] == len(artifact["re_derive"]["sites"])
    assert artifact["re_derive"]["count_live"] <= artifact["re_derive"]["count"]
    assert artifact["empty_tree"]["count"] == len(artifact["empty_tree"]["nodes"])
    assert sum(artifact["tree_classes"].values()) == len(reaching), (
        "a run-reaching node was classified outside the tree dimension"
    )
    assert len(artifact["tree_nodes"]) == len(reaching)
    undelta = [n["id"] for n in artifact["re_derive"]["delta"]["nodes"] if n["disposition"] == "undispositioned"]
    assert artifact["re_derive"]["delta"]["undispositioned"] == 0, (
        "nodes that reach a run only through the re-derive attributes and carry no excuse:\n  " + "\n  ".join(undelta)
    )

    def describe(node: dict) -> str:
        """One failing node with the run sites that make it run-reaching."""
        return node["id"] + "".join(f"\n      {s['where']}  {s['text']}" for s in node["sites"][:3])

    failures = []
    if report["deselected"] != 0:
        failures.append(
            f"the collecting child deselected {report['deselected']} item(s); a deselection narrows the items it "
            f"records, so the census would be blind to them. Look for -m/-k/--deselect in pytest addopts or in "
            f"conftest hooks."
        )
    if unexcused:
        failures.append(_unexcused_message(unexcused, describe))
    if stale:
        failures.append("stale excuse-table rows (remove them):\n  " + "\n  ".join(stale))
    if membership:
        failures.append("cluster-only membership is not certified:\n  " + "\n  ".join(membership))
    assert not failures, "\n\n".join(failures)


# ---- the golden-backed rule and its must-fail control -----------------------------------------------------------


def _probe_golden_reprocess(golden_multisim_analysis):
    golden_multisim_analysis.reprocess(start_with="consolidate")


def _probe_golden_real_run(golden_multisim_analysis):
    golden_multisim_analysis.run()


def _probe_golden_dry_run(golden_multisim_analysis):
    golden_multisim_analysis.run(dry_run=True)


def _probe_golden_with_compile(golden_multisim_analysis, tritonswmm_cpu_compiled):
    golden_multisim_analysis.reprocess(start_with="consolidate")


def _probe_cached_reprocess(synthetic_multisim_completed):
    synthetic_multisim_completed.reprocess(start_with="consolidate")


def _probe_node(func) -> dict:
    """Describe ``func`` with the census's own describer, as a collected node that is not marked ``compile_tier``."""
    names = list(inspect.signature(func).parameters)
    item = SimpleNamespace(
        function=func,
        fixturenames=names,
        nodeid=f"probe::{func.__name__}",
        get_closest_marker=lambda name: None,
        iter_markers=lambda: iter(()),
    )
    return _CallGraph().describe(item)


def _unexcused_probes(*funcs) -> list[str]:
    """The probe nodes the census would leave unexcused, by the same predicate as the census test."""
    nodes = [_probe_node(f) for f in funcs]
    unexcused = [n for n in nodes if n["sites"] and not (n["covered"] or n["skip"] or _all_sites_are_excused(n))]
    return [n["id"].split("::")[-1] for n in unexcused]


def test_a_golden_backed_reprocess_or_dry_run_is_excused() -> None:
    assert _unexcused_probes(_probe_golden_reprocess, _probe_golden_dry_run) == []


def test_the_golden_probes_are_run_reaching_and_golden_backed() -> None:
    """Control for the excusal: the probes reach a run and are classified golden-backed, so the empty list above
    means the rule excused them and not that the walk found nothing."""
    for func in (_probe_golden_reprocess, _probe_golden_real_run, _probe_golden_dry_run):
        node = _probe_node(func)
        assert node["sites"], func.__name__
        assert node["golden"], func.__name__
    assert not _probe_node(_probe_cached_reprocess)["golden"]
    assert not _probe_node(_probe_golden_with_compile)["golden"]


def test_a_golden_backed_real_run_stays_unexcused() -> None:
    """Must-fail control: the same golden-backed node with a real `.run()` site is not excused."""
    assert _unexcused_probes(_probe_golden_real_run) == ["_probe_golden_real_run"]


def test_a_reprocess_without_a_golden_stays_unexcused() -> None:
    """Must-fail control: the rule keys on the golden fixture, so a cached-tree reprocess and a golden node that
    also requests the compile are not excused by it."""
    assert _unexcused_probes(_probe_cached_reprocess, _probe_golden_with_compile) == [
        "_probe_cached_reprocess",
        "_probe_golden_with_compile",
    ]


def test_the_message_for_a_golden_backed_node_does_not_ask_for_the_compile() -> None:
    golden = _probe_node(_probe_golden_real_run)
    cached = _probe_node(_probe_cached_reprocess)
    golden_text = _unexcused_message([golden], lambda n: n["id"])
    assert "tritonswmm_cpu_compiled" not in golden_text
    assert "golden-backed" in golden_text
    assert "tritonswmm_cpu_compiled" in _unexcused_message([cached], lambda n: n["id"])


def test_the_tree_is_collected_once_however_many_tests_read_it(monkeypatch):
    """Property: any number of readers of the census report cause one collecting child, and each gets its own dict.

    Class: every caller of ``_collect_in_child`` in one pytest session. Why it is required: each collection cost the
    better part of a quarter hour on the cluster and four tests paid for it separately. What kills it: removing the
    cache, or a cache that hands every caller the same object so one caller's edit reaches the next.
    """
    calls: list[Path] = []

    def fake_child(out_path: Path) -> subprocess.CompletedProcess:
        calls.append(out_path)
        out_path.write_text('{"deselected": 0, "nodes": []}', encoding="utf-8")
        return subprocess.CompletedProcess([], 0, "", "")

    # A private cache over the same function: the real session cache is neither cleared nor filled by this test.
    monkeypatch.setattr(sys.modules[__name__], "run_collecting_child", fake_child)
    private_cache = functools.cache(_collected_report_text.__wrapped__)
    monkeypatch.setattr(sys.modules[__name__], "_collected_report_text", private_cache)
    first, second, third = _collect_in_child(), _collect_in_child(), _collect_in_child()
    first["nodes"].append("edited by the first reader")
    assert len(calls) == 1
    assert second == third == {"deselected": 0, "nodes": []}
