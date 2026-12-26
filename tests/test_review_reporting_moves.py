"""Independent oracle for the reporting/bundle splits.

Each test drives a public entry point or a split-off step that starts no process and opens no connection, with its
collaborators replaced, so it goes red where a split changed a signature, an output, the order of the calls, or
dropped the wiring to the extracted piece.
"""

from __future__ import annotations

from pathlib import Path

import hhemt.bundle._combine as combine
import hhemt.bundle.combined_snakefile_generator as generator
import hhemt.invalidating_fixes_skew as skew
import hhemt.workflow as workflow
from hhemt.sensitivity_analysis import TRITONSWMM_sensitivity_analysis
from tests.test_sensitivity_render_report_reprocess_refuses_stale_plots import _master as _reprocess_master

# --------------------------------------------------------------------------- bundle / combine


def test_render_combined_report_starts_the_report_step_after_the_child_rerender(tmp_path, monkeypatch):
    """``_render_combined_report`` calls the launch step as ``(output_path, formats=formats)``, after the re-render,
    and the default (no seam) is ``render_combined_report_via_snakemake``."""
    events: list[tuple] = []
    monkeypatch.setattr(generator, "_active_combined_selections", lambda _p: [])
    monkeypatch.setattr(combine, "_rerender_child_report_figures", lambda p: events.append(("rerender", p)))
    monkeypatch.setattr(
        generator, "render_combined_report_via_snakemake", lambda p, **kw: events.append(("default", p, kw))
    )

    combine._render_combined_report(None, None, tmp_path, formats=("zip",))
    assert events == [("rerender", tmp_path), ("default", tmp_path, {"formats": ("zip",)})]

    events.clear()
    combine._render_combined_report(None, None, tmp_path, report_step=lambda p, **kw: events.append(("seam", p, kw)))
    assert events == [("rerender", tmp_path), ("seam", tmp_path, {"formats": ("html", "zip")})]


# --------------------------------------------------------------------------- skew


def test_discover_version_skew_defaults_to_fetch_remote_registry_with_its_timeout(monkeypatch):
    seen = {}

    def _fetch(timeout):
        seen["timeout"] = timeout
        return None

    monkeypatch.setattr(skew, "fetch_remote_registry", _fetch)
    result = skew.discover_version_skew(local_version="0.8.5", timeout=1.25)
    assert seen == {"timeout": 1.25}
    assert result.reachable is False


# --------------------------------------------------------------------------- sensitivity


def test_sensitivity_preflight_names_the_snakefile_by_mode(tmp_path, monkeypatch):
    """Both modes pass the right Snakefile to the package check, and the same one back to ``render_report``."""
    from tests.test_sensitivity_render_report_reprocess_refuses_stale_plots import _RUNNING_SHA

    stand_in = _reprocess_master(tmp_path, monkeypatch, _RUNNING_SHA)
    checked: list[Path] = []
    monkeypatch.setattr(workflow, "_assert_snakefile_package_current", checked.append)
    for reprocess, name in ((False, "Snakefile"), (True, "Snakefile.reprocess")):
        got = TRITONSWMM_sensitivity_analysis._render_preflight(
            stand_in, reprocess=reprocess, declare_stale_plots=False
        )
        assert got == tmp_path / name and checked[-1] == got
