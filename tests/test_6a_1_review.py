"""Review of the DEM processing binding: the setup rule must link its system to its analysis.

DR-11 binds the surface record copy to the analysis "at analysis setup".
``TRITONSWMM_system.process_system_level_inputs`` binds only ``if self._analysis is not None``, and the analysis
constructor never sets ``system._analysis``.
``setup_workflow.main`` is the one non-CLI caller (the Snakemake setup rule); it builds the system and the analysis
and calls ``process_system_level_inputs`` without linking them, so a workflow-driven analysis never receives its
``surface_record.json`` and its DEM processing section always renders the absent banner.

POPULATION: the ``process_system_level_inputs`` call made by ``setup_workflow.main``.
DEFECT PREDICATE: the system it is called on carries no ``_analysis`` link, or one that is not the analysis built.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

from hhemt import setup_workflow as sw


class _RecordingSystem:
    gpu_compilation_backend = None
    enabled_adapter_keys: tuple[str, ...] = ()
    available_backends: list[str] = []

    def __init__(self) -> None:
        self.linked_analysis_at_prepare: object = "never called"

    def process_system_level_inputs(self, **_kwargs) -> None:
        self.linked_analysis_at_prepare = getattr(self, "_analysis", None)


def test_setup_rule_links_the_system_to_its_analysis_before_preparing_system_inputs(monkeypatch, tmp_path) -> None:
    system = _RecordingSystem()
    analysis = SimpleNamespace(cfg_analysis=SimpleNamespace(n_gpus=0))

    import hhemt.analysis
    import hhemt.config.loaders
    import hhemt.system

    monkeypatch.setattr(hhemt.system, "TRITONSWMM_system", lambda *a, **k: system)
    monkeypatch.setattr(hhemt.analysis, "TRITONSWMM_analysis", lambda *a, **k: analysis)
    monkeypatch.setattr(
        hhemt.config.loaders,
        "load_analysis_config",
        lambda *_a, **_k: SimpleNamespace(execution_environment="native"),
    )
    monkeypatch.setattr(sw, "_emit_runner_flag", lambda _args: None)

    system_yaml = tmp_path / "system.yaml"
    analysis_yaml = tmp_path / "analysis.yaml"
    system_yaml.write_text("")
    analysis_yaml.write_text("")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "setup_workflow",
            "--system-config",
            str(system_yaml),
            "--analysis-config",
            str(analysis_yaml),
            "--process-system-inputs",
        ],
    )
    assert sw.main() == 0
    assert system.linked_analysis_at_prepare is analysis
