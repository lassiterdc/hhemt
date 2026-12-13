"""Independent oracle for the launch-side decision extractions.

Each piece was cut out of a larger launch or render method so a test can reach it without a
launch. These tests do not repeat the piece's own happy path. They fail where the split broke
behaviour: a caller that stopped passing its argument through or stopped using the piece's
result, a call order that changed, a precedence that flipped, or an exit that was widened.
No test starts Snakemake, a solver, or a process.
"""

from __future__ import annotations

import ast
import inspect
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import hhemt.analysis as analysis_module
import hhemt.bundle as bundle_module
import hhemt.bundle._combine as combine_module
import hhemt.provenance as provenance
import hhemt.report_plot_ids as report_plot_ids
import hhemt.report_renderers._react_surgery as react_surgery
import hhemt.reprocess_snakefile_generator as generator
import hhemt.run_simulation as run_simulation_module
import hhemt.run_simulation_runner as runner
import hhemt.utils as hhemt_utils
import hhemt.workflow as workflow_module
from hhemt.config.report import AUTO_HTML_MAX_BYTES, DEFAULT_REPORT_CONFIG, report_config
from hhemt.exceptions import ConfigurationError
from hhemt.run_simulation import PMIX_GDS_FAILURE_TEXT, PMIxSharedMemoryError

# ---------------------------------------------------------------------------------------------
# The PMIx exit decision (run_simulation.raise_if_failed_solver_exit_names_pmix)
# ---------------------------------------------------------------------------------------------


def _log(tmp_path, text):
    path = tmp_path / "model.log"
    path.write_text(text)
    return path


@pytest.mark.parametrize("returncode", [1, 2, 137, -9, -11])
def test_every_nonzero_exit_over_the_pmix_text_raises(tmp_path, returncode):
    log = _log(tmp_path, f"x\nPMIX ERROR {PMIX_GDS_FAILURE_TEXT}:123\ny\n")
    with pytest.raises(PMIxSharedMemoryError):
        run_simulation_module.raise_if_failed_solver_exit_names_pmix(returncode, log, event_iloc=3, model_type="triton")


def test_a_zero_exit_never_raises_even_when_the_log_quotes_the_text(tmp_path):
    log = _log(tmp_path, f"warning only: {PMIX_GDS_FAILURE_TEXT}\n")
    run_simulation_module.raise_if_failed_solver_exit_names_pmix(0, log, event_iloc=3, model_type="triton")


@pytest.mark.parametrize("log_text", [None, "a clean failed log\n"])
def test_a_nonzero_exit_without_the_text_keeps_its_own_handling(tmp_path, log_text):
    log = None if log_text is None else _log(tmp_path, log_text)
    run_simulation_module.raise_if_failed_solver_exit_names_pmix(1, log, event_iloc=3, model_type="triton")


def test_the_pmix_error_carries_the_event_and_model_of_the_call(tmp_path):
    log = _log(tmp_path, f"{PMIX_GDS_FAILURE_TEXT}\n")
    with pytest.raises(PMIxSharedMemoryError) as raised:
        run_simulation_module.raise_if_failed_solver_exit_names_pmix(1, log, event_iloc=7, model_type="swmm")
    assert "7" in str(raised.value)
    assert "swmm" in str(raised.value)


# ---------------------------------------------------------------------------------------------
# The runner's incomplete-attempt accounting (run_simulation_runner._account_for_incomplete_run)
# ---------------------------------------------------------------------------------------------


class _Recorder:
    """Records the order of the four effects the accounting must perform."""

    def __init__(self, monkeypatch, *, fallback=None, fallback_error=None, pmix_error=None, bumped=2):
        self.calls = []
        recorder = self

        def _fallback(logfile, *, resumed_step, model_type):
            recorder.calls.append(("fallback", logfile, resumed_step, model_type))
            if fallback_error is not None:
                raise fallback_error
            return fallback

        def _pmix(logfile, *, event_iloc, model_type):
            recorder.calls.append(("pmix", logfile, event_iloc, model_type))
            if pmix_error is not None:
                raise pmix_error

        def _bump(scenario, model_type):
            recorder.calls.append(("bump", scenario, model_type))
            return bumped

        def _marker(ctx):
            recorder.calls.append(("marker", ctx))

        monkeypatch.setattr(run_simulation_module, "raise_if_pmix_gds_failure", _pmix)
        monkeypatch.setattr(runner, "_bump_terminal_failures", _bump)
        monkeypatch.setattr(runner, "_write_failed_marker", _marker)
        self.run = SimpleNamespace(fall_back_from_exchange_replay_refusal=_fallback)
        self.scenario = object()
        self.analysis = SimpleNamespace(cfg_analysis=SimpleNamespace(hpc_consecutive_failure_budget_simulate=5))
        self.marker_ctx = object()

    def account(self, logfile=Path("model.log")):
        return runner._account_for_incomplete_run(
            self.scenario,
            self.run,
            self.analysis,
            logfile,
            event_iloc=4,
            model_type="triton",
            resumed_step=11,
            marker_ctx=self.marker_ctx,
        )

    def names(self):
        return [c[0] for c in self.calls]


def test_incomplete_run_repairs_then_checks_pmix_then_counts_then_marks_and_returns_one(monkeypatch):
    rec = _Recorder(monkeypatch)
    assert rec.account() == 1
    assert rec.names() == ["fallback", "pmix", "bump", "marker"]
    assert rec.calls[0] == ("fallback", Path("model.log"), 11, "triton")
    assert rec.calls[1] == ("pmix", Path("model.log"), 4, "triton")
    assert rec.calls[2][1:] == (rec.scenario, "triton")
    assert rec.calls[3][1] is rec.marker_ctx


def test_a_pmix_log_raises_before_the_failure_is_counted_or_marked(monkeypatch):
    error = PMIxSharedMemoryError(4, "triton", Path("model.log"), "line")
    rec = _Recorder(monkeypatch, pmix_error=error)
    with pytest.raises(PMIxSharedMemoryError):
        rec.account()
    # The caller's except arm counts and marks once; counting here too would spend the budget twice.
    assert rec.names() == ["fallback", "pmix"]


def test_a_defect_in_the_resume_repair_is_not_a_second_failure(monkeypatch):
    rec = _Recorder(monkeypatch, fallback_error=RuntimeError("repair broke"))
    assert rec.account() == 1
    assert rec.names() == ["fallback", "pmix", "bump", "marker"]


def test_the_attempt_is_counted_and_marked_exactly_once(monkeypatch):
    rec = _Recorder(monkeypatch)
    rec.account()
    assert rec.names().count("bump") == 1
    assert rec.names().count("marker") == 1


def test_the_budget_line_reports_the_counter_and_the_configured_budget(monkeypatch, caplog):
    rec = _Recorder(monkeypatch, bumped=3)
    with caplog.at_level("ERROR"):
        rec.account()
    assert "Simulation did not complete successfully" in caplog.text
    assert "3 of 5 budgeted" in caplog.text


def test_an_uncounted_failure_logs_no_budget_line_but_still_marks(monkeypatch, caplog):
    rec = _Recorder(monkeypatch, bumped=None)
    with caplog.at_level("ERROR"):
        assert rec.account() == 1
    assert "budgeted" not in caplog.text
    assert "marker" in rec.names()


def test_a_fallback_that_acted_is_reported_with_its_message(monkeypatch, caplog):
    rec = _Recorder(monkeypatch, fallback=SimpleNamespace(message="set aside two checkpoints"))
    with caplog.at_level("WARNING"):
        rec.account()
    assert "set aside two checkpoints" in caplog.text


def test_main_returns_the_helpers_exit_code_with_arguments_that_bind():
    """A TypeError from a bad call would surface only on a failed solver attempt, which no fast test reaches."""
    tree = ast.parse(inspect.getsource(runner))
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = [
        n
        for n in ast.walk(main)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_account_for_incomplete_run"
    ]
    assert len(calls) == 1, "the incomplete-attempt branch of main must be the helper's only caller"
    call = calls[0]
    inspect.signature(runner._account_for_incomplete_run).bind(
        *[object()] * len(call.args), **{k.arg: object() for k in call.keywords}
    )
    assert [n for n in ast.walk(main) if isinstance(n, ast.Return) and n.value is call], (
        "main must return the helper's exit code, not discard it"
    )
    keywords = {k.arg: ast.unparse(k.value) for k in call.keywords}
    assert keywords["resumed_step"] == "sim_start_reporting_tstep"
    assert keywords["marker_ctx"] == "_marker_ctx"
    assert keywords["model_type"] == "model_type"
    assert keywords["event_iloc"] == "event_iloc"


# ---------------------------------------------------------------------------------------------
# The reprocess staging step (workflow.SnakemakeWorkflowBuilder._stage_reprocess_snakefile)
# ---------------------------------------------------------------------------------------------

_STAGE = workflow_module.SnakemakeWorkflowBuilder._stage_reprocess_snakefile


def _builder(method):
    return SimpleNamespace(cfg_analysis=SimpleNamespace(multi_sim_run_method=method))


@pytest.mark.parametrize(
    ("execution_mode", "config_method", "override"),
    [
        ("auto", "local", None),
        ("auto", "batch_job", None),
        ("auto", "local", "batch_job"),
        ("auto", "batch_job", "local"),
        ("auto", "1_job_many_srun_tasks", "local"),
        ("local", "batch_job", None),
        ("slurm", "local", None),
        ("slurm", "local", "local"),
    ],
)
def test_staging_resolves_the_mode_from_the_override_before_the_config(
    monkeypatch, tmp_path, execution_mode, config_method, override
):
    written = tmp_path / "Snakefile.reprocess"
    monkeypatch.setattr(generator, "write_reprocess_snakefile", lambda *_a, **_k: written)
    effective = override if override is not None else config_method
    path, mode = _STAGE(
        _builder(config_method),
        start_with="render",
        execution_mode=execution_mode,
        multi_sim_run_method_override=override,
        override_report_formats=None,
        verbose=False,
    )
    assert path == written
    assert mode == workflow_module.resolve_execution_locus(execution_mode, effective)


def test_the_staging_cases_reach_both_modes():
    modes = {
        workflow_module.resolve_execution_locus("auto", "local"),
        workflow_module.resolve_execution_locus("auto", "batch_job"),
    }
    assert modes == {"local", "slurm"}


def test_staging_hands_the_writer_the_builder_start_with_and_the_override(monkeypatch, tmp_path):
    seen = {}

    def _writer(builder, **kwargs):
        seen["builder"] = builder
        seen["kwargs"] = kwargs
        return tmp_path / "s"

    monkeypatch.setattr(generator, "write_reprocess_snakefile", _writer)
    builder = _builder("local")
    _STAGE(
        builder,
        start_with="consolidate",
        execution_mode="auto",
        multi_sim_run_method_override=None,
        override_report_formats=["zip"],
        verbose=False,
    )
    assert seen["builder"] is builder
    assert seen["kwargs"] == {"start_with": "consolidate", "override_report_formats": ["zip"]}


def test_an_unresolvable_mode_stops_before_a_snakefile_is_written(monkeypatch):
    calls = []
    monkeypatch.setattr(generator, "write_reprocess_snakefile", lambda *_a, **_k: calls.append(1))
    with pytest.raises(ConfigurationError):
        _STAGE(
            _builder("local"),
            start_with="render",
            execution_mode="auto",
            multi_sim_run_method_override="no-such-method",
            override_report_formats=None,
            verbose=False,
        )
    assert calls == []


def test_verbose_announces_the_submission_then_the_snakefile_and_quiet_prints_nothing(monkeypatch, tmp_path, capsys):
    written = tmp_path / "Snakefile.reprocess"
    monkeypatch.setattr(generator, "write_reprocess_snakefile", lambda *_a, **_k: written)
    kwargs = {
        "start_with": "process",
        "execution_mode": "auto",
        "multi_sim_run_method_override": None,
        "override_report_formats": None,
    }
    _STAGE(_builder("local"), verbose=False, **kwargs)
    assert capsys.readouterr().out == ""
    _STAGE(_builder("local"), verbose=True, **kwargs)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert "Submitting reprocess workflow" in lines[0]
    assert "start_with='process'" in lines[0] and "mode=local" in lines[0] and "method=local" in lines[0]
    assert str(written) in lines[1]


class _Guarded(Exception):
    pass


@pytest.mark.usefixtures("scheduler_binaries_absent")
@pytest.mark.parametrize("staged_mode", ["local", "slurm"])
def test_submit_reprocess_workflow_continues_with_the_staged_path_and_mode(monkeypatch, tmp_path, staged_mode):
    """`submit_reprocess_workflow` must use what the staging step returned, not recompute it.

    Simulation-bearing because: it calls submit_reprocess_workflow, a declared launch sink.
    """
    sentinel = tmp_path / "Snakefile.sentinel"
    monkeypatch.setattr(
        workflow_module.SnakemakeWorkflowBuilder,
        "_stage_reprocess_snakefile",
        lambda *_a, **_k: (sentinel, staged_mode),
    )
    seen = {"config_modes": []}

    def _guards(snakefile_path, **kwargs):
        seen["guard_path"] = snakefile_path
        raise _Guarded

    def _config(mode):
        seen["config_modes"].append(mode)
        return {}

    stand_in = SimpleNamespace(
        analysis_paths=SimpleNamespace(analysis_log_directory=tmp_path / "logs", analysis_dir=tmp_path),
        cfg_analysis=SimpleNamespace(local_cpu_cores_for_workflow=2, multi_sim_run_method="local"),
        _get_snakemake_base_cmd=lambda: ["snakemake"],
        generate_snakemake_config=_config,
        write_snakemake_config=lambda config, mode: tmp_path / "profile",
        _pre_snakemake_invocation_guards=_guards,
    )
    with pytest.raises(_Guarded):
        workflow_module.SnakemakeWorkflowBuilder.submit_reprocess_workflow(
            stand_in, start_with="render", dry_run=True, verbose=False
        )
    assert seen["guard_path"] == sentinel
    # Only a slurm stage builds a slurm profile.
    assert seen["config_modes"] == (["slurm"] if staged_mode == "slurm" else [])


@pytest.mark.usefixtures("scheduler_binaries_absent")
def test_submit_reprocess_workflow_forwards_every_staging_argument(monkeypatch):
    """Simulation-bearing because: it calls submit_reprocess_workflow, a declared launch sink."""
    seen = {}

    def _stage(self, **kwargs):
        seen["self"] = self
        seen["kwargs"] = kwargs
        raise _Guarded

    monkeypatch.setattr(workflow_module.SnakemakeWorkflowBuilder, "_stage_reprocess_snakefile", _stage)
    stand_in = SimpleNamespace()
    with pytest.raises(_Guarded):
        workflow_module.SnakemakeWorkflowBuilder.submit_reprocess_workflow(
            stand_in,
            start_with="consolidate",
            execution_mode="slurm",
            multi_sim_run_method_override="batch_job",
            override_report_formats=["html"],
            verbose=False,
        )
    assert seen["self"] is stand_in
    assert seen["kwargs"] == {
        "start_with": "consolidate",
        "execution_mode": "slurm",
        "multi_sim_run_method_override": "batch_job",
        "override_report_formats": ["html"],
        "verbose": False,
    }


# ---------------------------------------------------------------------------------------------
# The report-format decision, each owner: the piece against an independent computation,
# and each caller against the piece (the caller must pass `format` through and use the result)
# ---------------------------------------------------------------------------------------------


def _report_cfg(mode):
    data = DEFAULT_REPORT_CONFIG.model_dump()
    data["interactive"] = {
        **data["interactive"],
        "report_html_mode": mode,
        "plotly_js_mode": "inline",
        "tabulator_js_mode": "inline",
    }
    return report_config.model_validate(data)


def _figures(root, total):
    plots = root / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    with open(plots / "figure.html", "wb") as handle:
        handle.truncate(total)


def _expected(mode, total):
    if mode in ("html", "zip"):
        return mode
    return "html" if total < AUTO_HTML_MAX_BYTES else "zip"


GRID = [
    (m, t)
    for m in ("html", "zip", "auto")
    for t in (0, AUTO_HTML_MAX_BYTES - 1, AUTO_HTML_MAX_BYTES, 3 * AUTO_HTML_MAX_BYTES)
]


@pytest.mark.parametrize(("mode", "total"), GRID)
def test_the_bundle_piece_matches_an_independent_computation(tmp_path, mode, total):
    _figures(tmp_path, total)
    stand_in = SimpleNamespace(_root=tmp_path, _cfg_analysis=SimpleNamespace(report=_report_cfg(mode)))
    assert bundle_module.Bundle._report_format(stand_in, None) == _expected(mode, total)


@pytest.mark.parametrize(("mode", "total"), GRID)
def test_the_analysis_piece_matches_an_independent_computation(tmp_path, mode, total):
    _figures(tmp_path, total)
    stand_in = SimpleNamespace(
        analysis_paths=SimpleNamespace(analysis_dir=tmp_path), cfg_analysis=SimpleNamespace(report=_report_cfg(mode))
    )
    assert analysis_module.TRITONSWMM_analysis._report_format(stand_in, None) == _expected(mode, total)


def test_the_analysis_piece_prefers_a_private_report_config_over_cfg_analysis(tmp_path):
    _figures(tmp_path, 0)
    stand_in = SimpleNamespace(
        analysis_paths=SimpleNamespace(analysis_dir=tmp_path),
        _cfg_report=_report_cfg("zip"),
        cfg_analysis=SimpleNamespace(report=_report_cfg("html")),
    )
    assert analysis_module.TRITONSWMM_analysis._report_format(stand_in, None) == "zip"


class _Exploding:
    @property
    def report(self):
        raise AssertionError("the setting must not be read when a format is named")


@pytest.mark.parametrize("explicit", ["html", "zip"])
def test_a_named_format_is_returned_untouched_and_the_setting_is_not_read(tmp_path, explicit):
    _figures(tmp_path, 3 * AUTO_HTML_MAX_BYTES)
    assert (
        bundle_module.Bundle._report_format(SimpleNamespace(_root=tmp_path, _cfg_analysis=_Exploding()), explicit)
        == explicit
    )
    assert (
        analysis_module.TRITONSWMM_analysis._report_format(
            SimpleNamespace(analysis_paths=SimpleNamespace(analysis_dir=tmp_path), cfg_analysis=_Exploding()), explicit
        )
        == explicit
    )
    assert combine_module.CombinedBundle._report_format(SimpleNamespace(_root=tmp_path), explicit) == explicit


def test_the_combined_piece_sums_every_child_and_ignores_loose_files(tmp_path):
    third = AUTO_HTML_MAX_BYTES // 3
    _figures(tmp_path, third)
    for name in ("a", "b", "c"):
        _figures(tmp_path / "child_crates" / name, third)
    # A loose file beside the child folders is not a child bundle.
    (tmp_path / "child_crates" / "stray.txt").write_bytes(b"x" * AUTO_HTML_MAX_BYTES)
    # Four thirds of the threshold across root and three children: over the line.
    assert combine_module.CombinedBundle._report_format(SimpleNamespace(_root=tmp_path), None) == "zip"
    # One child alone is under it.
    one = SimpleNamespace(_root=tmp_path / "child_crates" / "a")
    assert combine_module.CombinedBundle._report_format(one, None) == "html"


def test_the_combined_piece_without_child_crates_reads_the_root_alone(tmp_path):
    _figures(tmp_path, AUTO_HTML_MAX_BYTES - 1)
    assert combine_module.CombinedBundle._report_format(SimpleNamespace(_root=tmp_path), None) == "html"


@pytest.mark.parametrize("passed", [None, "html", "zip"])
def test_combined_regenerate_report_renders_what_the_piece_returned(monkeypatch, tmp_path, passed):
    monkeypatch.setattr(provenance, "assert_plots_match_running_build", lambda *_a, **_k: None)
    seen = {}

    def _piece(self, format):
        seen["piece_arg"] = format
        return "zip"  # deliberately not what the stand-in's own figures would give

    def _render(_a, _b, root, formats):
        seen["formats"] = formats
        (root / "analysis_report.zip").write_bytes(b"r")

    monkeypatch.setattr(combine_module.CombinedBundle, "_report_format", _piece)
    monkeypatch.setattr(combine_module, "_render_combined_report", _render)
    stand_in = SimpleNamespace(_is_archive=False, _root=tmp_path)
    out = combine_module.CombinedBundle.regenerate_report(stand_in, format=passed)
    assert seen["piece_arg"] == passed
    assert seen["formats"] == ("zip",)
    assert out == tmp_path / "analysis_report.zip"


@pytest.mark.parametrize("passed", [None, "html"])
def test_bundle_regenerate_report_renders_what_the_piece_returned(monkeypatch, tmp_path, passed):
    """Simulation-bearing because: it calls Bundle.regenerate_report, a declared render sink."""
    import hhemt.bundle.snakefile_generator as snakefile_generator

    monkeypatch.setattr(provenance, "assert_plots_match_running_build", lambda *_a, **_k: None)
    monkeypatch.setattr(report_plot_ids, "member_labels_from_status", lambda _d: {})
    monkeypatch.setattr(report_plot_ids, "event_sidebar_labels_from_status", lambda _d: {})
    monkeypatch.setattr(workflow_module, "_emit_report_artifacts", lambda *_a, **_k: None)
    monkeypatch.setattr(workflow_module, "_brand_theme_css_map", lambda _t: {})
    monkeypatch.setattr(snakefile_generator, "write_regeneration_snakefile", lambda *_a, **_k: None)
    monkeypatch.setattr(react_surgery, "apply_post_process_surgery", lambda text, **kw: text)
    monkeypatch.setattr(react_surgery, "apply_post_process_surgery_to_zip", lambda _p, **kw: None)
    seen = {}

    def _piece(self, format):
        seen["piece_arg"] = format
        return "zip"

    def _tee(cmd, *_a, **_k):
        if "--report" in cmd:
            seen["report_target"] = Path(cmd[cmd.index("--report") + 1])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(bundle_module.Bundle, "_report_format", _piece)
    monkeypatch.setattr(bundle_module, "run_subprocess_with_tee", _tee)
    (tmp_path / "analysis_report.zip").write_text("rendered")
    stand_in = SimpleNamespace(
        _root=tmp_path,
        _cfg_analysis=SimpleNamespace(
            report=_report_cfg("html"), toggle_sensitivity_analysis=False, brand_theme=None, analysis_id="b"
        ),
        _read_static_backend=lambda: "plotly",
        _assert_render_inputs_present=lambda: None,
    )
    out = bundle_module.Bundle.regenerate_report(stand_in, format=passed)
    assert seen["piece_arg"] == passed
    assert seen["report_target"] == tmp_path / "analysis_report.zip"
    assert out == tmp_path / "analysis_report.zip"


class _SnakemakeReached(Exception):
    pass


@pytest.mark.parametrize("passed", [None, "html"])
def test_analysis_render_report_renders_what_the_piece_returned(monkeypatch, tmp_path, passed):
    """Simulation-bearing because: it calls TRITONSWMM_analysis.render_report, a declared render sink."""

    def _run(cmd, *_a, **_k):
        raise _SnakemakeReached(Path(cmd[cmd.index("--report") + 1]))

    monkeypatch.setattr(subprocess, "run", _run)
    monkeypatch.setattr(provenance, "assert_plots_match_running_build", lambda *_a, **_k: None)
    monkeypatch.setattr(hhemt_utils, "report_rule_figure_stems", lambda _a, **_k: frozenset())
    monkeypatch.setattr(workflow_module, "_assert_snakefile_package_current", lambda _p: None)
    monkeypatch.setattr(workflow_module, "_brand_theme_css_map", lambda _t: {})
    monkeypatch.setattr(analysis_module, "_emit_report_artifacts", lambda *_a, **_k: None)
    seen = {}

    def _piece(self, format):
        seen["piece_arg"] = format
        return "zip"

    monkeypatch.setattr(analysis_module.TRITONSWMM_analysis, "_report_format", _piece)
    stand_in = SimpleNamespace(
        analysis_paths=SimpleNamespace(analysis_dir=tmp_path),
        cfg_analysis=SimpleNamespace(
            report=_report_cfg("html"), toggle_sensitivity_analysis=False, brand_theme=None, analysis_id="a"
        ),
    )
    with pytest.raises(_SnakemakeReached) as reached:
        analysis_module.TRITONSWMM_analysis.render_report(stand_in, format=passed)
    assert seen["piece_arg"] == passed
    assert reached.value.args[0] == tmp_path / "analysis_report.zip"
