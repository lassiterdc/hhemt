"""A sweep's member process rules take each model's own scope, not the analysis-wide one.

``generate_master_snakefile_content(which="both")`` writes one ``process_{model}_member_*`` rule
per model and member. Its shell line passes the runner ``--which {scope}``. The runner's
precondition for the TRITON arm is that a TRITON-writing model of the same scenario completed
(``process_simulation.write_timeseries_outputs``), and a stock-SWMM scenario shares its
scenario with the coupled run. If every rule is handed the analysis-wide ``both``, the
stock-SWMM process job waits on the coupled run through a dependency the rule's ``input:``
does not state, fails until that run finishes and spends its retries. The three-event smoke of
the Norfolk resolution experiment measured it: 51 failed attempts, 16 of 18 stock-SWMM process
rules out of retries, and the orchestrator failed.

The Snakefile comes from the real generator on a builder made without ``__init__``, with
configs built by ``model_construct``, one member with one event, and every plot builder
replaced by one that writes nothing. No analysis is constructed, no solver runs and no
Snakemake process starts.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from hhemt.config.analysis import analysis_config
from hhemt.config.eda import eda_config
from hhemt.config.report import DEFAULT_REPORT_CONFIG, report_config
from hhemt.report_renderers._reporting_sets import get_reporting_set
from hhemt.sensitivity_classes import ClassPair, ClassTable
from hhemt.workflow import RuleEmissionContext, SensitivityAnalysisWorkflowBuilder

# The scope each model's process step needs, written out here and not read from the generator's helper:
# the coupled model writes both sets, the surface-only model the TRITON set, the drainage-only model the SWMM set.
_OWN_SCOPE = {"tritonswmm": "both", "triton": "TRITON", "swmm": "SWMM"}
_QUIET_BUILDERS = (
    "system_overview",
    "per_sim",
    "per_analysis_summary",
    "scenario_status_appendix",
    "errors_and_warnings",
    "disk_utilization",
    "metadata",
    "workflow_performance",
)


def _builder(tmp_path: Path, models: tuple[str, ...]) -> SensitivityAnalysisWorkflowBuilder:
    """A sensitivity-master workflow builder for a one-member, one-event stand-in that enables ``models``."""
    report = report_config.model_validate(
        {**DEFAULT_REPORT_CONFIG.model_dump(), "reporting_set": "compute_config_byte_identity"}
    )
    cfg_analysis = analysis_config.model_construct(
        adapter_keys=list(models),
        report=report,
        eda=eda_config(),
        clear_raw="none",
        toggle_sensitivity_analysis=True,
        analysis_id="sweep-process-scope",
        multi_sim_run_method="local",
        process_in_sim_rule=False,
    )
    experiment = MagicMock()
    experiment.cfg_analysis = cfg_analysis
    experiment._active_reporting_set = get_reporting_set("compute_config_byte_identity")
    experiment._cfg_report = report
    experiment.analysis_paths.analysis_dir = tmp_path
    experiment.analysis_paths.analysis_log_directory = tmp_path / "logs"
    experiment._get_enabled_model_types = lambda: list(models)

    builder = object.__new__(SensitivityAnalysisWorkflowBuilder)
    builder.experiment = experiment
    builder.system = SimpleNamespace(enabled_adapter_keys=tuple(models))
    member_dir = tmp_path / "members" / "member_0"
    member = SimpleNamespace(
        cfg_analysis=analysis_config.model_construct(
            adapter_keys=list(models),
            run_mode="serial",
            n_mpi_procs=1,
            n_omp_threads=1,
            n_gpus=0,
            n_nodes=1,
            hpc_time_min_per_sim=30,
            mem_gb_per_cpu=2,
            clear_raw="none",
        ),
        cfg_hpc_system=None,
        analysis_config_yaml=tmp_path / "member0.yaml",
        _system=SimpleNamespace(system_config_yaml=tmp_path / "system.yaml"),
        df_sims=pd.DataFrame(index=[0]),
        _retrieve_weather_indexer_using_integer_index=lambda i: {"event_id": i},
        analysis_paths=SimpleNamespace(analysis_dir=member_dir, simulation_directory=member_dir / "sims"),
    )
    builder.sensitivity_analysis = MagicMock()
    builder.sensitivity_analysis.class_table = ClassTable(
        adapter_keys=tuple(models),
        pairs=tuple(ClassPair(member_id="0", adapter_key=m, status="head", head="0") for m in models),
    )
    builder.sensitivity_analysis.members = {"0": member}
    builder.sensitivity_analysis.independent_vars = []
    builder.sensitivity_analysis.member_prefix = "member"
    builder.sensitivity_analysis._write_member_id_fingerprint = lambda *_a, **_kw: None
    builder.unique_system_targets = [
        SimpleNamespace(
            target_id=0, analysis_ids=["0"], system_config_yaml=tmp_path / "system.yaml", target_partition=None
        )
    ]
    builder.python_executable = "python"
    builder._container_process_prefix = ""
    builder._process_python_executable = "python"
    base = MagicMock()
    for name in (
        "_build_resource_block",
        "_get_config_args",
        "_get_conda_env_path",
        "_emit_wait_for_sim_rule_block",
        "_build_export_scenario_status_rule",
    ):
        getattr(base, name).return_value = ""
    for name in _QUIET_BUILDERS:
        getattr(base, f"_build_plot_rule_block_{name}").return_value = ""
    # The return for a member not configured for the write-through, which this stand-in member is (no `process`).
    base._build_member_write_through_rules.return_value = ("", [])
    base._get_report_cfg_static_backend.return_value = "plotly"
    base._resolve_gpu_alloc_mode.return_value = "gres"
    base._resolved_simulate_retries.return_value = 0
    base._resolved_execution_locus = None
    base._make_rule_emission_context.return_value = RuleEmissionContext(
        python_executable="python",
        log_dir_rel="_logs",
        conda_env_path="",
        config_args_str="--system-config s.yaml --analysis-config a.yaml",
        is_sensitivity=True,
        static_backend="plotly",
    )
    builder._base_builder = base
    builder._build_plot_rule_block_per_sim_per_member = lambda **_kw: ""
    builder._build_plot_rule_block_sensitivity_benchmarking = lambda *_a, **_kw: ""
    return builder


def _process_scopes(content: str) -> dict[str, set[str]]:
    """The ``--which`` values the generated member process rules pass, by the ``--model-type`` they run."""
    scopes: dict[str, set[str]] = {}
    for rule in re.finditer(r"^rule (process_\w+_member_\S+):\n(.*?)(?=^rule |\Z)", content, re.M | re.S):
        shell = re.search(r"--model-type (\w+) \\\n\s+--which (\w+) \\", rule.group(2))
        assert shell, f"no --model-type/--which pair in {rule.group(1)}"
        scopes.setdefault(shell.group(1), set()).add(shell.group(2))
    return scopes


def test_each_models_process_rule_takes_its_own_scope_under_the_default_scope(tmp_path) -> None:
    """Under the analysis-wide ``both``, each model's member process rule passes that model's own scope.

    Property: the ``--which`` of ``process_{model}_member_*`` is ``both`` for the coupled model,
    ``TRITON`` for the surface-only model and ``SWMM`` for the stock-SWMM model.
    Class: one member with one event, all three in-tree models enabled together, the default
    scope. The stock-SWMM model is the member of the class the defect lived in; the coupled model
    pins that the fix leaves its rule as it was.
    Why it is required: a stock-SWMM process rule handed ``both`` requires a completed TRITON-writing
    model of the same scenario, so it fails until the coupled run ends and spends its retries; the
    rule's ``input:`` names no such dependency, so the graph cannot order it.
    What kills it: emitting the analysis-wide value for every model, as the generator did.
    A second correct implementation under which it still passes: making the stock-SWMM process
    rule's ``input:`` name the coupled run's flag and keeping ``both`` (the test would then fail,
    which is right, because the scope is the contract this test pins).
    """
    builder = _builder(tmp_path, tuple(_OWN_SCOPE))

    scopes = _process_scopes(builder.generate_master_snakefile_content(which="both", compression_level=5))

    assert scopes == {model: {scope} for model, scope in _OWN_SCOPE.items()}


@pytest.mark.parametrize("scope", ["TRITON", "SWMM"])
def test_an_explicit_analysis_scope_still_applies_to_every_models_process_rule(tmp_path, scope) -> None:
    """An explicit ``TRITON`` or ``SWMM`` analysis scope is passed unchanged to every model's process rule.

    Property: with ``which="TRITON"`` or ``which="SWMM"``, every member process rule passes that value.
    Class: the two explicit scopes, all three in-tree models enabled together.
    Why it is required: the per-model scope replaces only the default ``both``; a user's explicit
    restriction of what the sweep processes must not be rewritten into the model's natural scope.
    What kills it: applying the per-model scope whatever the analysis-wide value is.
    A second correct implementation under which it still passes: none that rewrites an explicit scope.
    """
    builder = _builder(tmp_path, tuple(_OWN_SCOPE))

    scopes = _process_scopes(builder.generate_master_snakefile_content(which=scope, compression_level=5))

    assert scopes == {model: {scope} for model in _OWN_SCOPE}
