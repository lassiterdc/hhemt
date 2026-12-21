"""``emit_bundle`` redraws a stale Errors-and-Warnings figure before its age guard (DR-6, AC-B1-1).

Solver-free: the analysis is a ``SimpleNamespace`` carrying only what the shared re-render helper and
``emit_bundle`` read up to the point after the age guard (``analysis_paths.analysis_dir``,
``cfg_analysis.report.interactive.static_backend``, ``cfg_analysis.analysis_id``). The REAL renderer
and the REAL ``_assert_report_not_older_than_read_model`` run; the emit is stopped at the next step
(the stale-figure check) by a sentinel, so reaching it proves the guard passed as post-condition.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import hhemt.bundle._emit as E
from hhemt.bundle._emit import emit_bundle
from hhemt.report_renderers import errors_and_warnings as EW

W_OLD = "retired_check_witness_alpha"
W_NEW = "current_check_witness_omega"
FIG_REL = "plots/errors_and_warnings/validation_report.html"


class _Reached(Exception):
    """Private sentinel: the emit passed the age guard."""


def _report_json(check_name: str) -> str:
    return json.dumps(
        {"checks": [{"name": check_name, "level": "system", "passed": True, "summary": "ok", "details": []}]}
    )


def _tree(tmp_path: Path, *, figure: bool = True) -> Path:
    analysis_dir = tmp_path / "analysis"
    (analysis_dir / "plots" / "errors_and_warnings").mkdir(parents=True)
    (analysis_dir / "plots" / "errors_and_warnings" / "validation_report.manifest.json").write_text("{}")
    read_model = analysis_dir / "validation_report.json"
    read_model.write_text(_report_json(W_NEW))
    if figure:
        fig = analysis_dir / FIG_REL
        fig.write_text(f"<html>{W_OLD}</html>")
        # Strictly older than the read-model, by a margin no filesystem tick can blur.
        old = read_model.stat().st_mtime - 100
        os.utime(fig, (old, old))
    return analysis_dir


def _analysis(analysis_dir: Path) -> SimpleNamespace:
    cfg = SimpleNamespace(
        analysis_id="aid",
        execution_environment="native",
        sensitivity_analysis=None,
        report=SimpleNamespace(
            interactive=SimpleNamespace(static_backend="plotly"),
            errors_and_warnings=SimpleNamespace(render_inline_css=lambda: ""),
        ),
    )
    return SimpleNamespace(cfg_analysis=cfg, analysis_paths=SimpleNamespace(analysis_dir=analysis_dir))


def _emit_to_guard(tmp_path: Path, monkeypatch, analysis_dir: Path) -> dict:
    """Run emit_bundle with the REAL guard; stop at the first step after it."""
    seen: dict = {}
    real_guard = E._assert_report_not_older_than_read_model

    def _guard(adir):
        real_guard(adir)
        seen["guard_passed"] = True

    def _stop(*a, **k):
        seen["next_step"] = True
        raise _Reached

    monkeypatch.setattr(E, "_assert_report_not_older_than_read_model", _guard)
    monkeypatch.setattr(E, "_check_stale_figures", _stop)
    with pytest.raises(_Reached):
        emit_bundle(_analysis(analysis_dir), tmp_path / "out" / "b.zip")
    return seen


def test_stale_figure_is_redrawn_from_the_newer_read_model_before_the_guard(tmp_path, monkeypatch):
    """Property: a figure transcribing an obsolete check, older than a read-model carrying a different one, is redrawn
        in place by the emit: it holds the new check name, not the old, and its mtime is not older than the
        read-model's, so the unchanged guard passes.

    Class: staleness repair at emit (AC-B1-1).
    Why required: before DR-6 the emit refused such a tree, so a re-persisted read-model blocked every bundle.
    Killed by: not calling the helper from emit_bundle; calling it after the guard; redrawing without writing the file.
    Second correct implementation: redrawing unconditionally whenever the figure exists.
    """
    analysis_dir = _tree(tmp_path)
    seen = _emit_to_guard(tmp_path, monkeypatch, analysis_dir)
    fig = analysis_dir / FIG_REL
    text = fig.read_text()
    assert W_NEW in text
    assert W_OLD not in text
    assert fig.stat().st_mtime >= (analysis_dir / "validation_report.json").stat().st_mtime
    assert seen == {"guard_passed": True, "next_step": True}


def test_fresh_figure_is_not_redrawn(tmp_path, monkeypatch):
    """Property: a figure not older than the read-model is left byte-for-byte alone.

    Class: must-not-fire twin.
    Why required: a redraw on a correct tree would churn every emit and hide the figure the DAG produced.
    Killed by: redrawing unconditionally.
    Second correct implementation: a freshness test using `<=` that still skips an equal tick.
    """
    analysis_dir = _tree(tmp_path)
    fig = analysis_dir / FIG_REL
    rm_m = (analysis_dir / "validation_report.json").stat().st_mtime
    os.utime(fig, (rm_m + 50, rm_m + 50))
    before = (fig.read_bytes(), fig.stat().st_mtime)
    _emit_to_guard(tmp_path, monkeypatch, analysis_dir)
    assert (fig.read_bytes(), fig.stat().st_mtime) == before


def test_absent_figure_is_not_created(tmp_path, monkeypatch):
    """Property: with no figure on disk the emit creates none (the guard skips an absent figure too).

    Class: must-not-fire twin (absent).
    Why required: neither caller may create a report figure the DAG never emitted.
    Killed by: rendering into absence.
    Second correct implementation: the helper returning None on an absent path.
    """
    analysis_dir = _tree(tmp_path, figure=False)
    _emit_to_guard(tmp_path, monkeypatch, analysis_dir)
    assert not (analysis_dir / FIG_REL).exists()


def test_helper_returns_none_when_absent_and_path_when_present(tmp_path):
    """Property: the shared helper returns None and writes nothing for an absent figure, the rendered path otherwise.

    Class: helper contract (the seam analysis.eda() shares).
    Why required: eda() relies on the absent-skip as well.
    Killed by: dropping the existence gate.
    Second correct implementation: a caller-side exists() check with the helper always rendering.
    """
    analysis_dir = _tree(tmp_path, figure=False)
    analysis = _analysis(analysis_dir)
    assert EW.rerender_errors_and_warnings_figure(analysis) is None
    assert not (analysis_dir / FIG_REL).exists()
    (analysis_dir / FIG_REL).write_text(f"<html>{W_OLD}</html>")
    assert EW.rerender_errors_and_warnings_figure(analysis) == analysis_dir / FIG_REL
    assert W_NEW in (analysis_dir / FIG_REL).read_text()
