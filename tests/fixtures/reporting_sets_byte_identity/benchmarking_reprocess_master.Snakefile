# Auto-generated reprocess-scoped master Snakefile for sensitivity analysis
# Re-runs downstream stages (per-member consolidate + master consolidation +
# plots + render) against existing per-member sim completion flags. No
# simulation or scenario-preparation rules are emitted.

import os
from datetime import datetime as _dt
from hhemt.report_renderers._figure_emission import format_sources_rst as _fmt_sources_rst

try:
    from hhemt.provenance import _describe_version
    _toolkit_version = _describe_version()
except Exception:
    _toolkit_version = "unknown"

config["analysis_id"] = 'synth_sensitivity'
config["toolkit_version"] = _toolkit_version
config["n_sims"] = 4
config["is_sensitivity"] = True
config["n_members"] = 4
config["independent_vars"] = ['n_devices']
config["group_by_var"] = 'analysis.run_mode'
config["report"] = {"generated_at": _dt.now().isoformat(timespec="seconds")}

MEMBER_EVENT_PAIRS_MEMBER = []
MEMBER_EVENT_PAIRS_EVT = []

report: "report/workflow_description.rst"

onstart:
    shell("mkdir -p _status {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/synth_sensitivity/logs/sims {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/synth_sensitivity/logs")

onerror:
    shell("""
        python -m hhemt.export_scenario_status \
            --system-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/system_config.yaml \
            --analysis-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/analysis_config.yaml \
            > {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/synth_sensitivity/logs/export_scenario_status.log 2>&1
    """)


rule all:
    input:
        "_status/f_consolidate_experiment_complete.flag", "plots/system_overview.html", "plots/per_analysis/summary_table.html", "plots/appendix/scenario_status.html", "plots/errors_and_warnings/validation_report.html", "plots/disk_utilization.html", "plots/metadata.html", "plots/workflow_performance.html", "scenario_status.csv", "workflow_summary.md", expand("plots/sensitivity/benchmarking/benchmarking__{independent_var}.vs.total.html", independent_var=['n_devices']), "plots/dem_processing.html", "analysis_report.format"

rule experiment_consolidation:
    input: 
    output: "_status/f_consolidate_experiment_complete.flag"
    log: "{PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/synth_sensitivity/logs/experiment_consolidation.log"
    conda: "{REPO_ROOT}/workflow/envs/hhemt.yaml"
    resources:
        slurm_partition="None",
        runtime=30,
        tasks=1,
        cpus_per_task=1,
        mem_mb=12000,
        nodes=1
    shell:
        """
        mkdir -p {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/synth_sensitivity/logs/sims {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/synth_sensitivity/logs _status
        python -m hhemt.consolidate_workflow \
            --system-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/system_config.yaml \
            --analysis-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/analysis_config.yaml \
            --consolidate-sensitivity-analysis-outputs \
            --allow-incomplete \
            --which both \
            --compression-level 5 \
            --flag-output {output} \
            --rule-name experiment_consolidation \
            2>&1 | tee {log}
        """

rule plot_system_overview:
    input:
        consolidated = "_status/f_consolidate_experiment_complete.flag",
    output:
        report(
            "plots/system_overview.html",
            caption="report/captions/system_map.rst",
            category="System Information",
            labels={"figure": "System map"},
        )
    params:
        source_paths_rst = lambda w, output: __import__("hhemt.workflow", fromlist=["_sources_rst_from_manifest"])._sources_rst_from_manifest(output[0]),
    log: "logs/plots/system_overview.log"
    conda: "{REPO_ROOT}/workflow/envs/hhemt.yaml"
    resources: mem_mb=2000, time_min=10
    shell:
        """
        {PYTHON} -m hhemt.report_renderers._cli system_overview \
            --system-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/system_config.yaml \
            --analysis-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/analysis_config.yaml \
            --output {output} \
            2>&1 | tee {log}
        """

rule plot_per_analysis_summary_table:
    input:
        "scenario_status.csv",
        consolidated = "_status/f_consolidate_experiment_complete.flag",
    output:
        report(
            "plots/per_analysis/summary_table.html",
            caption="report/captions/per_analysis_summary_table.rst",
            category="Workflow Status",
            subcategory="Workflow Health Summary",
            labels={"figure": "Summary table"},
        )
    params:
        source_paths_rst = lambda w, output: __import__("hhemt.workflow", fromlist=["_sources_rst_from_manifest"])._sources_rst_from_manifest(output[0]),
    log: "logs/plots/per_analysis_summary_table.log"
    conda: "{REPO_ROOT}/workflow/envs/hhemt.yaml"
    resources: mem_mb=2000, time_min=5
    shell:
        """
        {PYTHON} -m hhemt.report_renderers._cli per_analysis_summary \
            --system-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/system_config.yaml \
            --analysis-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/analysis_config.yaml \
            --output {output} \
            2>&1 | tee {log}
        """

rule plot_scenario_status_appendix:
    input:
        "scenario_status.csv",
        consolidated = "_status/f_consolidate_experiment_complete.flag",
    output:
        report(
            "plots/appendix/scenario_status.html",
            caption="report/captions/scenario_status_appendix.rst",
            category="Appendix",
            subcategory="Scenario Status",
            labels={"figure": "Per-scenario status table"},
        )
    params:
        source_paths_rst = lambda w, output: __import__("hhemt.workflow", fromlist=["_sources_rst_from_manifest"])._sources_rst_from_manifest(output[0]),
    log: "logs/plots/scenario_status_appendix.log"
    conda: "{REPO_ROOT}/workflow/envs/hhemt.yaml"
    resources: mem_mb=1000, time_min=5
    shell:
        """
        {PYTHON} -m hhemt.report_renderers._cli scenario_status_appendix \
            --system-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/system_config.yaml \
            --analysis-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/analysis_config.yaml \
            --output {output} \
            2>&1 | tee {log}
        """

rule plot_errors_and_warnings:
    input:
        "scenario_status.csv",
        "validation_report.json",
        consolidated = "_status/f_consolidate_experiment_complete.flag",
    output:
        report(
            "plots/errors_and_warnings/validation_report.html",
            caption="report/captions/errors_and_warnings.rst",
            category="Errors and Warnings",
            subcategory="Validation Report",
            labels={"figure": "Validation report"},
        )
    params:
        source_paths_rst = lambda w, output: __import__("hhemt.workflow", fromlist=["_sources_rst_from_manifest"])._sources_rst_from_manifest(output[0]),
    log: "logs/plots/errors_and_warnings.log"
    conda: "{REPO_ROOT}/workflow/envs/hhemt.yaml"
    resources: mem_mb=1000, time_min=5
    shell:
        """
        {PYTHON} -m hhemt.report_renderers._cli errors_and_warnings \
            --system-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/system_config.yaml \
            --analysis-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/analysis_config.yaml \
            --output {output} \
            2>&1 | tee {log}
        """

rule plot_disk_utilization:
    input:
        consolidated = "_status/f_consolidate_experiment_complete.flag",
    output:
        report(
            "plots/disk_utilization.html",
            caption="report/captions/disk_utilization.rst",
            category="System Information",
            labels={"figure": "Disk Utilization"},
        )
    params:
        source_paths_rst = lambda w, output: __import__("hhemt.workflow", fromlist=["_sources_rst_from_manifest"])._sources_rst_from_manifest(output[0]),
    log: "logs/plots/disk_utilization.log"
    conda: "{REPO_ROOT}/workflow/envs/hhemt.yaml"
    resources: mem_mb=1000, time_min=5
    shell:
        """
        {PYTHON} -m hhemt.report_renderers._cli disk_utilization \
            --system-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/system_config.yaml \
            --analysis-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/analysis_config.yaml \
            --output {output} \
            2>&1 | tee {log}
        """

rule plot_metadata:
    input:
        "scenario_status.csv",
        "validation_report.json",
        consolidated = "_status/f_consolidate_experiment_complete.flag",
    output:
        report(
            "plots/metadata.html",
            caption="report/captions/metadata.rst",
            category="Metadata",
            labels={"figure": "Metadata"},
        )
    params:
        source_paths_rst = lambda w, output: __import__("hhemt.workflow", fromlist=["_sources_rst_from_manifest"])._sources_rst_from_manifest(output[0]),
    log: "logs/plots/metadata.log"
    conda: "{REPO_ROOT}/workflow/envs/hhemt.yaml"
    resources: mem_mb=1000, time_min=5
    shell:
        """
        {PYTHON} -m hhemt.report_renderers._cli metadata \
            --system-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/system_config.yaml \
            --analysis-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/analysis_config.yaml \
            --output {output} \
            2>&1 | tee {log}
        """

rule plot_workflow_performance:
    input:
        "scenario_status.csv",
        consolidated = "_status/f_consolidate_experiment_complete.flag",
    output:
        report(
            "plots/workflow_performance.html",
            caption="report/captions/workflow_performance.rst",
            category="Workflow Performance",
            labels={"figure": "Workflow performance"},
        )
    params:
        source_paths_rst = lambda w, output: __import__("hhemt.workflow", fromlist=["_sources_rst_from_manifest"])._sources_rst_from_manifest(output[0]),
    log: "logs/plots/workflow_performance.log"
    conda: "{REPO_ROOT}/workflow/envs/hhemt.yaml"
    resources: mem_mb=1000, time_min=5
    shell:
        """
        {PYTHON} -m hhemt.report_renderers._cli workflow_performance \
            --system-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/system_config.yaml \
            --analysis-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/analysis_config.yaml \
            --output {output} \
            2>&1 | tee {log}
        """

rule plot_dem_processing:
    input:
        consolidated = "_status/f_consolidate_experiment_complete.flag",
    output:
        report(
            "plots/dem_processing.html",
            caption="report/captions/dem_processing.rst",
            category="System Information",
            subcategory="DEM Processing",
            labels={"figure": "DEM processing"},
        )
    params:
        source_paths_rst = lambda w, output: __import__("hhemt.workflow", fromlist=["_sources_rst_from_manifest"])._sources_rst_from_manifest(output[0]),
    log: "_logs/plots/dem_processing.log"
    conda: "{REPO_ROOT}/workflow/envs/hhemt.yaml"
    resources: mem_mb=1000, time_min=5
    shell:
        """
        {PYTHON} -m hhemt.report_renderers._cli dem_processing \
            --system-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/system_config.yaml \
            --analysis-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/analysis_config.yaml \
            --output {output} \
            2>&1 | tee {log}
        """

localrules: export_scenario_status

rule export_scenario_status:
    input:
        "_status/f_consolidate_experiment_complete.flag",
        "_status/toolkit_build.stamp",
    output:
        csv = "scenario_status.csv",
        md  = "workflow_summary.md",
        # The read-model is written by THIS rule's shell (the post-CSV
        # persist_validation_report call in export_scenario_status.main) and was previously
        # undeclared. Snakemake builds its DAG from declared interfaces, so an undeclared
        # side-effect write to a file that plot_errors_and_warnings declares as an INPUT
        # (_build_plot_rule_block_errors_and_warnings) cannot propagate: the plot
        # rule is evaluated against the JSON's mtime at BUILD time, classified up to date,
        # excluded -- and then this rule rewrites the JSON after the DAG is fixed, creating
        # an inversion with no scheduled consumer.
        #
        # SAFETY (measured): two rules declaring one output is NOT a silent smell
        # -- Snakemake raises AmbiguousRuleException at DAG BUILD naming both rules. This
        # declaration does not create that case: no other rule declares or writes the
        # read-model; its only other writer, TRITONSWMM_analysis.eda, runs in-process
        # outside the workflow and declares nothing. The invariant this rests on is that the
        # read-model stays declared in EXACTLY ONE rule; break it and the failure is loud.
        #
        # SCOPE, stated so this is not over-read: declaring the output is a real fix for a
        # real defect. It is NOT established as the cause of the 2026-08-13 failures --
        # run 3's job stats ("all 1, render_report 1, total 2") show this rule never ran,
        # so something else wrote the read-model at 01:44:50, and that writer is
        # analysis.eda(), which calls persist_validation_report in-process, outside the
        # workflow.
        read_model = "validation_report.json",
    log: "{PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/synth_sensitivity/logs/export_scenario_status.log"
    conda: "{REPO_ROOT}/workflow/envs/hhemt.yaml"
    resources:
        slurm_partition="None",
        runtime=10,
        tasks=1,
        cpus_per_task=1,
        mem_mb=1000,
        nodes=1
    shell:
        """
        {PYTHON} -m hhemt.export_scenario_status \
            --system-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/system_config.yaml \
            --analysis-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/analysis_config.yaml \
            2>&1 | tee {log}
        """

INDEPENDENT_VARS = ['n_devices']

rule plot_sensitivity_benchmarking:
    input:
        "scenario_status.csv",
        master = "_status/f_consolidate_experiment_complete.flag",
    output:
        report(
            "plots/sensitivity/benchmarking/benchmarking__{independent_var}.vs.total.html",
            caption="report/captions/sensitivity_benchmarking.rst",
            category="Key Results",
            subcategory="Benchmarking",
            labels={"independent_var": "{independent_var}", "figure": "vs Total runtime", "models": "TRITON-SWMM"},
        )
    wildcard_constraints:
        independent_var="[A-Za-z0-9_.]+",
    params:
        source_paths_rst = lambda w, output: __import__("hhemt.workflow", fromlist=["_sources_rst_from_manifest"])._sources_rst_from_manifest(output[0]),
    log: "logs/plots/sensitivity_benchmarking_{independent_var}.log"
    conda: "{REPO_ROOT}/workflow/envs/hhemt.yaml"
    resources: mem_mb=4000, time_min=10
    shell:
        """
        {PYTHON} -m hhemt.report_renderers._cli sensitivity_benchmarking \
            --system-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/system_config.yaml \
            --analysis-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/analysis_config.yaml \
            --independent-var {wildcards.independent_var} \
            --output {output} \
            2>&1 | tee {log}
        """

rule render_report:
    input:
        "plots/system_overview.html",
        "plots/per_analysis/summary_table.html",
        "plots/appendix/scenario_status.html",
        "plots/errors_and_warnings/validation_report.html",
        "plots/disk_utilization.html",
        "plots/metadata.html",
        "plots/workflow_performance.html",
        "scenario_status.csv",
        "workflow_summary.md",
        expand("plots/sensitivity/benchmarking/benchmarking__{independent_var}.vs.total.html", independent_var=['n_devices']),
        "plots/dem_processing.html"
    output:
        "analysis_report.format"
    log: "{PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/synth_sensitivity/logs/render_report.log"
    resources:
        slurm_partition="None",
        runtime=30,
        tasks=1,
        cpus_per_task=1,
        mem_mb=2000,
        nodes=1
    shell:
        """
        python -m hhemt.render_report_runner \
            --system-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/system_config.yaml \
            --analysis-config {PYTEST_TMP}/test_reprocess_master_byte_ide0/synthetic_test_runs/synth_sensitivity/analysis_config.yaml \
            --reprocess \
            2>&1 | tee {log}
        """
