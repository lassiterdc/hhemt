"""RC3: explicitly run on Rivanna scratch; never select for local workstation acceptance.

A real synthetic workflow crosses two network files, two DEM resolutions and two
compute configurations (including serial), lists all three production adapters,
and renders the four model-selection pages. No solver execution is mocked.
"""

import json
from itertools import product

import pandas as pd
import pytest

from hhemt.report_renderers.model_selection import PAGES
from hhemt.sensitivity_classes import CLASS_TABLE_NAME, read_class_table
from hhemt.swmm_runnable import _parse, _render, _tokens
from tests.fixtures.test_case_builder import retrieve_synth_TRITON_SWMM_test_case
from tests.utils_for_testing import assert_analysis_workflow_completed_successfully


@pytest.mark.requires_snakemake_subprocess
def test_model_selection_procedure_end_to_end(
    synth_all_models_analysis_cached,
    tritonswmm_cpu_compiled,
    triton_only_cpu_compiled,
    tmp_path,
    capsys,
):
    """Simulation-bearing because: it runs model selection over compiled TRITON, TRITON-SWMM and SWMM builds."""
    source = synth_all_models_analysis_cached._system.cfg_system.SWMM_model
    original = tmp_path / "network_original.inp"
    original.write_bytes(source.read_bytes())
    sections = _parse(source.read_text())
    changed = False
    for section in sections:
        if section.name != "XSECTIONS":
            continue
        for index, line in enumerate(section.lines):
            fields = _tokens(line)
            if fields and not line.lstrip().startswith(";"):
                fields[2] = str(float(fields[2]) * 1.1)
                section.lines[index] = " ".join(fields) + "\n"
                changed = True
                break
        if changed:
            break
    assert changed, "synthetic network must provide a cross-section contrast"
    detail = tmp_path / "network_detail.inp"
    detail.write_text(_render(sections))
    resolution = synth_all_models_analysis_cached._system.cfg_system.target_dem_resolution
    rows = []
    for index, (network, cell_size, mode) in enumerate(
        product((original, detail), (resolution, resolution * 2), ("serial", "openmp"))
    ):
        rows.append(
            {
                "member_id": str(index),
                "analysis.analysis_id": f"selection_{index}",
                "system.SWMM_model": str(network),
                "system.target_dem_resolution": cell_size,
                "analysis.run_mode": mode,
                "analysis.n_mpi_procs": 1,
                "analysis.n_omp_threads": 2 if mode == "openmp" else 1,
                "analysis.n_gpus": 0,
                "analysis.swmm_threads": 1,
            }
        )
    matrix = tmp_path / "members.csv"
    pd.DataFrame(rows).set_index("member_id").to_csv(matrix)
    case = retrieve_synth_TRITON_SWMM_test_case(
        analysis_name="model_selection_rc3",
        n_events=1,
        adapter_keys=("triton", "tritonswmm", "swmm"),
        sensitivity_csv=matrix,
        start_from_scratch=True,
        runs_root_override=tmp_path / "runs",
        additional_analysis_configs={
            "run_mode": "serial",
            "n_mpi_procs": 1,
            "n_omp_threads": 1,
            "n_gpus": 0,
            "swmm_threads": 1,
            "report": {
                "reporting_set": ["sensitivity", "model_selection"],
                "model_selection": {"base_adapter_key": "tritonswmm", "base_member_id": "0"},
            },
        },
    )
    analysis = case.analysis
    planned = analysis.sensitivity.class_table
    preflight = capsys.readouterr().out
    expected_runs = sum(pair.status == "head" for pair in planned.pairs)
    assert f"Total: {expected_runs} planned runs" in preflight
    root = analysis.analysis_paths.analysis_dir
    assert read_class_table(root) == planned
    before = json.loads((root / CLASS_TABLE_NAME).read_text())
    analysis.run()
    assert_analysis_workflow_completed_successfully(analysis)
    assert json.loads((root / CLASS_TABLE_NAME).read_text()) == before
    for page in PAGES:
        output = root / "plots" / "model_selection" / f"model_selection__{page}.html"
        assert output.is_file(), f"workflow did not render {page}"
        manifest = json.loads(output.with_suffix(".manifest.json").read_text())
        assert manifest["renderer_data"]["page"] == page
        if page == "selection":
            assert manifest["renderer_data"]["data_point_count"] == expected_runs
    report = analysis.render_report(format="html")
    assert report.is_file()
    assert "Model Selection" in report.read_text()
