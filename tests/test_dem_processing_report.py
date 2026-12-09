"""AC-F2-1 (DR-11): the DEM processing section reads the surface record copy the analysis bound to itself.

The record a system holds is replaced whenever it prepares a new surface; the analysis binds a copy of the
record it took up, ships that copy in the bundle and draws its DEM processing section from that copy alone.
These tests pin that chain with record files written directly (no surface preparation, no solver), a stub
analysis carrying only the attributes the binder and the renderer read, and the real bundle harvest.

Every test writes only ``tmp_path`` files; none compiles or runs a solver.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

import hhemt.workflow as wf
from hhemt.analysis import TRITONSWMM_analysis
from hhemt.bundle._emit import _harvest_sources
from hhemt.bundle._path_policy import SURFACE_RECORD_FILENAME, SURFACE_RECORD_SHA256_FILENAME
from hhemt.report_renderers import dem_processing
from hhemt.report_renderers._figure_emission import harvest_source_paths
from hhemt.report_renderers._provenance_audit import audit_renderer_io
from hhemt.report_renderers._reporting_sets import REPORTING_SETS, RendererSelection, ReportingSet, get_reporting_set
from hhemt.surface.record import SurfaceRecord


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _record(tag: str) -> SurfaceRecord:
    """A record whose stages, checksums and node names all carry ``tag``, so two records never share a token."""
    read_year = {"data_year": "2021/2021", "data_year_origin": "read"}
    unknown_year = {"data_year": "unknown", "data_year_origin": "unknown"}
    dem = {
        "name": f"dem_{tag}",
        "path": f"/system/raw/dem_{tag}.tif",
        "sha256": _sha(f"dem-{tag}"),
        "role": "elevation",
        **read_year,
    }
    cover = {
        "name": f"landcover_{tag}",
        "path": f"/system/raw/cover_{tag}.tif",
        "sha256": _sha(f"lc-{tag}"),
        "role": "land_cover",
        **unknown_year,
    }
    merged = {"product": "merged_native", "path": f"/system/surface/{tag}/merged.tif", "sha256": _sha(f"merged-{tag}")}
    filled = {
        "product": "dem_storage_filled",
        "path": f"/system/surface/{tag}/filled.tif",
        "sha256": _sha(f"filled-{tag}"),
    }
    fill_params = {"node": f"Pond_{tag}", "fill_elevation_m": 3.5, "top_of_storage_elevation": 4.25}
    return SurfaceRecord.model_validate(
        {
            "stages": [
                {
                    "stage": "merge",
                    "inputs": [dem],
                    "operations": [{"op": "merge_sources", "params": {"precedence": [f"dem_{tag}"]}}],
                    "outputs": [merged],
                },
                {
                    "stage": "storage_fill",
                    "inputs": [dem],
                    "operations": [{"op": "raise_to_storage_fill", "params": fill_params}],
                    "outputs": [filled],
                },
            ],
            "data_years": {
                "observed": ["2021/2021"],
                "acknowledged": ["2019/2019", "2021/2021"],
                "unknown": [f"landcover_{tag}"],
                "inputs": [dem, cover],
            },
        }
    )


def _analysis(root: Path, name: str) -> SimpleNamespace:
    """The attributes the binder and the renderer read."""
    directory = root / name
    directory.mkdir(parents=True)
    return SimpleNamespace(
        analysis_paths=SimpleNamespace(analysis_dir=directory), cfg_analysis=SimpleNamespace(analysis_id=name)
    )


def _bind(analysis: SimpleNamespace, system_record: Path, *, overwrite: bool = False) -> Path | None:
    return TRITONSWMM_analysis.bind_surface_record(analysis, system_record, overwrite)  # type: ignore[arg-type]


def _render(analysis: SimpleNamespace) -> str:
    output = Path(analysis.analysis_paths.analysis_dir) / "plots" / "dem_processing.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    with audit_renderer_io(output, analysis.analysis_paths.analysis_dir, renderer_name="dem_processing"):
        dem_processing.render(analysis, SimpleNamespace(), output)  # type: ignore[arg-type]
    return output.read_text()


def _bundle_of(analysis: SimpleNamespace, root: Path) -> SimpleNamespace:
    """Ship the analysis's declared sources and plots to a bundle root by the bundle's own harvest, as emit does."""
    analysis_dir = Path(analysis.analysis_paths.analysis_dir)
    declared = harvest_source_paths(analysis_dir / "plots", analysis_dir)
    entries, _absent, _shallow = _harvest_sources(declared, analysis_dir)
    bundle_root = root / "bundle"
    for archive_name, source in entries.items():
        target = bundle_root / archive_name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    shutil.copytree(analysis_dir / "plots", bundle_root / "plots", dirs_exist_ok=True)
    return SimpleNamespace(analysis_paths=SimpleNamespace(analysis_dir=bundle_root), cfg_analysis=analysis.cfg_analysis)


@pytest.fixture
def system_record(tmp_path: Path) -> Path:
    path = tmp_path / "system" / "surface" / "10m" / "record.json"
    _record("r1").write(path)
    return path


def test_live_and_bundle_cite_the_bound_surface_and_a_later_analysis_cites_the_later_one(
    tmp_path: Path, system_record: Path
) -> None:
    """Prepare R1, set up, prepare R2, render live and from a bundle: both cite R1; a later analysis cites R2."""
    first = _analysis(tmp_path, "first")
    _bind(first, system_record)

    _record("r2").write(system_record)  # the system prepares a new surface after the first analysis took up R1
    _bind(first, system_record)  # a resume does not re-bind
    live = _render(first)
    bundled = _render(_bundle_of(first, tmp_path))

    for page in (live, bundled):
        assert _sha("dem-r1") in page and _sha("merged-r1") in page and "Pond_r1" in page
        assert _sha("dem-r2") not in page and "Pond_r2" not in page

    second = _analysis(tmp_path, "second")
    _bind(second, system_record)
    after = _render(second)
    assert _sha("dem-r2") in after and _sha("merged-r2") in after
    assert _sha("dem-r1") not in after


def test_rebinding_replaces_the_copy_only_when_the_analysis_rebinds(tmp_path: Path, system_record: Path) -> None:
    """The copy changes only on ``overwrite_system_inputs``; its sidecar is always the sha256 of the copy."""
    analysis = _analysis(tmp_path, "a")
    directory = Path(analysis.analysis_paths.analysis_dir)
    assert _bind(analysis, system_record) == directory / SURFACE_RECORD_FILENAME
    r1_bytes = system_record.read_bytes()
    assert (directory / SURFACE_RECORD_FILENAME).read_bytes() == r1_bytes
    assert (directory / SURFACE_RECORD_SHA256_FILENAME).read_text().strip() == hashlib.sha256(r1_bytes).hexdigest()

    _record("r2").write(system_record)
    _bind(analysis, system_record)
    assert (directory / SURFACE_RECORD_FILENAME).read_bytes() == r1_bytes

    _bind(analysis, system_record, overwrite=True)
    r2_bytes = system_record.read_bytes()
    assert r2_bytes != r1_bytes
    assert (directory / SURFACE_RECORD_FILENAME).read_bytes() == r2_bytes
    assert (directory / SURFACE_RECORD_SHA256_FILENAME).read_text().strip() == hashlib.sha256(r2_bytes).hexdigest()


def test_a_copy_without_its_sidecar_is_rebound(tmp_path: Path, system_record: Path) -> None:
    """A crash between the two writes leaves a copy with no sidecar; the next bind restores the pair."""
    analysis = _analysis(tmp_path, "a")
    sidecar = Path(analysis.analysis_paths.analysis_dir) / SURFACE_RECORD_SHA256_FILENAME
    _bind(analysis, system_record)
    sidecar.unlink()
    _bind(analysis, system_record)
    assert sidecar.is_file()


def test_no_system_record_binds_nothing(tmp_path: Path) -> None:
    analysis = _analysis(tmp_path, "a")
    assert _bind(analysis, tmp_path / "system" / "record.json") is None
    assert not (Path(analysis.analysis_paths.analysis_dir) / SURFACE_RECORD_FILENAME).exists()


def test_analysis_with_no_copy_renders_the_absent_banner_and_reads_no_system_record(
    tmp_path: Path, system_record: Path
) -> None:
    """The system holds a record, the analysis bound none: the page says so and declares only its own files."""
    analysis = _analysis(tmp_path, "unbound")
    page = _render(analysis)
    assert "No surface record is bound to this analysis" in page
    assert _sha("dem-r1") not in page
    manifest_path = Path(analysis.analysis_paths.analysis_dir) / "plots" / "dem_processing.manifest.json"
    declared = json.loads(manifest_path.read_text())["source_paths_relative"]
    assert sorted(declared) == sorted([SURFACE_RECORD_FILENAME, SURFACE_RECORD_SHA256_FILENAME])


def test_the_section_lists_stages_storage_fill_and_the_data_year_decision(tmp_path: Path, system_record: Path) -> None:
    """Each stage's inputs, operations and outputs, the elevations, the acknowledgement and the unknown inputs."""
    analysis = _analysis(tmp_path, "a")
    _bind(analysis, system_record)
    page = _render(analysis)
    assert "Stage 1: merge" in page and "Stage 2: storage_fill" in page
    assert "merge_sources" in page and "merged.tif" in page
    assert "Pond_r1" in page and "3.5" in page and "4.25" in page
    assert "2019/2019" in page and "2021/2021" in page  # the acknowledgement and the observed set
    assert page.count("landcover_r1") >= 2  # the unknown input is named in the summary and in the input rows
    assert "/system/raw" not in page, "only file names reach the page, never the producer's absolute paths"


def test_a_copy_that_differs_from_its_sidecar_says_so(tmp_path: Path, system_record: Path) -> None:
    analysis = _analysis(tmp_path, "a")
    _bind(analysis, system_record)
    (Path(analysis.analysis_paths.analysis_dir) / SURFACE_RECORD_SHA256_FILENAME).write_text(_sha("other") + "\n")
    assert "differs from the checksum file" in _render(analysis)


class _Host(wf._ReportingSetDispatchMixin):
    """A dispatcher host with marker-returning builders for every unconditional renderer of the analysis sets."""

    def __init__(self, analysis_stub: SimpleNamespace, active: ReportingSet) -> None:
        self.analysis = analysis_stub
        self._active = active

    def _resolve_active_reporting_set(self, analysis):
        return self._active

    def _resolve_disabled_renderers(self, analysis):
        return list(analysis.disabled)

    def _build_plot_rule_block_system_overview(self, input_flag=None, ctx=None):
        return "SO\n"

    def _build_plot_rule_block_per_sim(self, ctx=None):
        return "PSIM\n"

    def _build_plot_rule_block_per_analysis_summary(self, input_flag=None, ctx=None):
        return "PA\n"

    def _build_plot_rule_block_scenario_status_appendix(self, input_flag=None, ctx=None):
        return "SS\n"

    def _build_plot_rule_block_errors_and_warnings(self, input_flag=None, ctx=None):
        return "EW\n"

    def _build_plot_rule_block_disk_utilization(self, input_flag=None, ctx=None):
        return "DISK\n"

    def _build_plot_rule_block_metadata(self, input_flag=None, ctx=None):
        return "META\n"

    def _build_plot_rule_block_workflow_performance(self, input_flag=None, ctx=None):
        return "WFPERF\n"

    def _build_plot_rule_block_dem_processing(self, input_flag=None, ctx=None):
        return "DEMPROC\n"


def _carrying_sets() -> list[str]:
    return [
        name
        for name, rset in REPORTING_SETS.items()
        if any(sel.builder_key == "dem_processing" for sel in rset.renderer_selection)
    ]


def test_the_analysis_sets_carry_the_section_and_the_combined_set_does_not() -> None:
    carrying = _carrying_sets()
    assert {"default", "sensitivity", "benchmarking"} <= set(carrying)
    assert "combined" not in carrying


@pytest.mark.parametrize("set_name", ["default", "sensitivity"])
def test_the_dispatcher_emits_the_section_once_and_a_disabled_key_drops_it(set_name: str) -> None:
    """Emission and the enumeration helper agree: written exactly when the set carries it and the key is enabled."""
    active = get_reporting_set(set_name)
    # Conditional renderers of the set are skipped by their predicates; only the unconditional ones are under test.
    inputs = {"member_event_pairs_member": [], "independent_vars": []}
    enabled = _Host(SimpleNamespace(disabled=[]), active)
    out = enabled._emit_active_set_plot_rules(active, input_flag="f", predicate_inputs=inputs)
    assert out.count("DEMPROC") == 1
    assert [tmpl.rule_name for tmpl in enabled._dem_processing_templates()] == ["plot_dem_processing"]

    disabled = _Host(SimpleNamespace(disabled=["dem_processing"]), active)
    out = disabled._emit_active_set_plot_rules(
        active, input_flag="f", predicate_inputs=inputs, disabled=["dem_processing"]
    )
    assert "DEMPROC" not in out
    assert disabled._dem_processing_templates() == ()


def test_a_set_that_omits_the_section_neither_emits_nor_enumerates_it() -> None:
    bare = ReportingSet(name="_bare", category_order=(), renderer_selection=(RendererSelection("system_overview"),))
    host = _Host(SimpleNamespace(disabled=[]), bare)
    assert host._emit_active_set_plot_rules(bare, input_flag="f") == "SO\n"
    assert host._dem_processing_templates() == ()


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_the_output_extension_resolves_under_both_backends(backend: str) -> None:
    assert wf._resolve_rule_all_extensions(backend)["dem_processing"] == ".html"


def test_the_workflow_setup_path_binds_the_record_the_live_report_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drive ``setup_workflow.main`` with the real system method: the analysis it builds ends up holding the copy."""
    import sys

    import hhemt.adapters._triton_family as triton_family
    import hhemt.analysis
    import hhemt.config.loaders
    import hhemt.surface.runner
    import hhemt.system
    from hhemt import setup_workflow
    from hhemt.surface.locator import SurfaceProducts

    cfg_system = SimpleNamespace(system_directory=tmp_path / "system", target_dem_resolution=10.0)
    record_path = SurfaceProducts.for_system(cfg_system).record
    _record("r1").write(record_path)
    analysis = _analysis(tmp_path, "live")
    analysis.cfg_analysis.n_gpus = 0
    analysis.bind_surface_record = lambda record, overwrite: _bind(analysis, record, overwrite=overwrite)

    class _System:
        gpu_compilation_backend = None
        enabled_adapter_keys: tuple[str, ...] = ()
        available_backends: list[str] = []
        _analysis = None
        process_system_level_inputs = hhemt.system.TRITONSWMM_system.process_system_level_inputs

        def __init__(self) -> None:
            self.cfg_system = cfg_system

    monkeypatch.setattr(hhemt.system, "TRITONSWMM_system", lambda *a, **k: _System())
    monkeypatch.setattr(hhemt.analysis, "TRITONSWMM_analysis", lambda *a, **k: analysis)
    monkeypatch.setattr(
        hhemt.config.loaders, "load_analysis_config", lambda *_a, **_k: SimpleNamespace(execution_environment="native")
    )
    monkeypatch.setattr(hhemt.surface.runner, "prepare_surface", lambda *_a, **_k: None)
    monkeypatch.setattr(triton_family, "write_system_grids", lambda *_a, **_k: None)
    monkeypatch.setattr(setup_workflow, "_emit_runner_flag", lambda _args: None)
    (tmp_path / "s.yaml").write_text("")
    (tmp_path / "a.yaml").write_text("")
    argv = [
        "setup_workflow",
        "--system-config",
        str(tmp_path / "s.yaml"),
        "--analysis-config",
        str(tmp_path / "a.yaml"),
    ]
    monkeypatch.setattr(sys, "argv", [*argv, "--process-system-inputs"])

    assert setup_workflow.main() == 0
    page = _render(analysis)
    assert _sha("dem-r1") in page and "No surface record is bound" not in page
