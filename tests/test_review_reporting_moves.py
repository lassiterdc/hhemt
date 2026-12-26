"""Independent oracle for the reporting/bundle splits.

Each test drives the ORIGINAL public entry point (``regenerate_report``, ``_fetch_deposit_files``, ``publish``,
``_download_tritonswmm_source``, ``_compile_SWMM_locked``, ``run_snakemake_local``,
``render_report``, ``main``, ``plan``,
``run_chunk``, ``fetch_remote_registry``, ``discover_version_skew``, ``_render_combined_report``) with only the
process / network boundary replaced, so it goes red where a split changed a signature, an output, the order of the
calls, or dropped the wiring from the entry point to the extracted piece. The moved tests call the pieces directly and
cannot see those.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import sys
import urllib.error
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import hhemt.bundle as bundle
import hhemt.bundle._combine as combine
import hhemt.bundle.combined_snakefile_generator as generator
import hhemt.bundle.snakefile_generator as snakefile_generator
import hhemt.experiments as ex
import hhemt.invalidating_fixes_skew as skew
import hhemt.provenance as provenance
import hhemt.publishing as publishing
import hhemt.report_plot_ids as report_plot_ids
import hhemt.report_renderers._react_surgery as react_surgery
import hhemt.suite._runner as R
import hhemt.workflow as workflow
from hhemt.exceptions import ConfigurationError, ProcessingError, PublishError, StalePlotsError
from hhemt.experiments import TRITON_SWMM_experiment
from hhemt.report_renderers._reporting_sets import get_reporting_set
from hhemt.sensitivity_analysis import TRITONSWMM_sensitivity_analysis
from hhemt.system import TRITONSWMM_system
from tests.hydroshare_fakes import FakeBagHS
from tests.test_bundle_regenerate_report_category_order import _cfg_analysis
from tests.test_combine_sidebar_order import _write_child
from tests.test_hydroshare_fetch_bounded import _FakeClock
from tests.test_publishing import _RecordingSession
from tests.test_sensitivity_render_report_refuses_stale_plots import _STALE_MASTERS
from tests.test_sensitivity_render_report_refuses_stale_plots import _master as _stale_master
from tests.test_sensitivity_render_report_reprocess_refuses_stale_plots import _master as _reprocess_master
from tests.test_setup_target_resources import _fake_swmm_self
from tests.test_suite_complement_runner_review import _args as _complement_args
from tests.test_suite_complement_runner_review import _run_dir
from tests.test_suite_tail_element import _stand_in_repo
from tests.test_workflow_local_failure_message import _block, _log

pytestmark = pytest.mark.contract("reporting-split-wiring")

# --------------------------------------------------------------------------- bundle / combine


@pytest.mark.parametrize("fmt", ["html", "zip"])
@pytest.mark.parametrize("set_name", ["benchmarking", "combined"])
def test_regenerate_report_runs_snakemake_then_surgery_and_returns_the_report(monkeypatch, tmp_path, fmt, set_name):
    """``regenerate_report`` still starts Snakemake first, then applies the surgery to that file,
    with the set's order.

    Simulation-bearing because: it drives Bundle.regenerate_report, a report launch, with the process call replaced.
    """
    events: list[str] = []
    captured: dict = {}
    monkeypatch.setattr(provenance, "assert_plots_match_running_build", lambda *_a, **_kw: None)
    monkeypatch.setattr(report_plot_ids, "member_labels_from_status", lambda _d: {})
    monkeypatch.setattr(report_plot_ids, "event_sidebar_labels_from_status", lambda _d: {})
    monkeypatch.setattr(workflow, "_emit_report_artifacts", lambda *_a, **_kw: None)
    monkeypatch.setattr(workflow, "_brand_theme_css_map", lambda _t: {})
    monkeypatch.setattr(snakefile_generator, "write_regeneration_snakefile", lambda *_a, **_kw: None)

    def _run(*_a, **_kw):
        events.append("snakemake")
        return SimpleNamespace(returncode=0)

    def _html(text, **kwargs):
        events.append("surgery")
        captured.update(kwargs)
        return text

    def _zip(_path, **kwargs):
        events.append("surgery")
        captured.update(kwargs)

    monkeypatch.setattr(bundle, "run_subprocess_with_tee", _run)
    monkeypatch.setattr(react_surgery, "apply_post_process_surgery", _html)
    monkeypatch.setattr(react_surgery, "apply_post_process_surgery_to_zip", _zip)
    (tmp_path / f"analysis_report.{fmt}").write_text("rendered")
    stand_in = SimpleNamespace(
        _root=tmp_path,
        _cfg_analysis=_cfg_analysis(set_name),
        _read_static_backend=lambda: "plotly",
        _assert_render_inputs_present=lambda: None,
    )
    out = bundle.Bundle.regenerate_report(stand_in, format=fmt)

    assert events[0] == "snakemake" and events[-1] == "surgery"
    assert out == tmp_path / f"analysis_report.{fmt}"
    assert list(captured["category_order"]) == list(get_reporting_set(set_name).category_order)


def test_combined_render_hands_the_surgery_fixed_then_child_categories(tmp_path, monkeypatch):
    """The real ``render_combined_report_via_snakemake`` passes ``_combined_category_order``'s list to each format.

    Simulation-bearing because: it drives the combined-report Snakemake launch step with the process runner replaced.
    """
    import hhemt.subprocess_utils as subprocess_utils

    bundle_root = tmp_path / "combined"
    _write_child(bundle_root, "expA_tritonswmm", "maps_fig")
    _write_child(bundle_root, "expA_triton", "maps_fig")
    (bundle_root / "cfg_system.yaml").write_text("{}\n", encoding="utf-8")
    calls: list[list[str]] = []

    def _fake_run(cmd, logfile=None, cwd=None, echo_to_stdout=False):
        calls.append(list(cmd))
        if "--report" in cmd:
            Path(cmd[cmd.index("--report") + 1]).write_text("<html><body></body></html>", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    def _refuse(*_a, **_k):
        raise AssertionError("reached the real subprocess runner")

    orders: list[list[str]] = []

    def _surgery(html_text, **kwargs):
        orders.append(list(kwargs["category_order"]))
        return html_text

    monkeypatch.setattr(generator, "run_subprocess_with_tee", _fake_run)
    monkeypatch.setattr(subprocess_utils, "run_subprocess_with_tee", _refuse)
    monkeypatch.setattr(react_surgery, "apply_post_process_surgery", _surgery)
    generator.render_combined_report_via_snakemake(bundle_root, formats=("html",))

    assert [("--touch" in c, "--report" in c) for c in calls] == [(True, False), (False, True)]
    expected = list(get_reporting_set("combined").category_order) + generator._distinct_child_categories(bundle_root)
    assert orders == [expected]
    assert generator._combined_category_order(bundle_root) == expected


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


# --------------------------------------------------------------------------- experiments / HydroShare


def _bag_zip(path: Path, files: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return path


def test_fetch_deposit_files_lands_a_downloaded_bag_and_removes_the_zip(tmp_path):
    """The HydroShare arm downloads, lands the bag at ``dest`` and leaves no zip beside it.

    Simulation-bearing because: it drives the deposit fetch end to end over a fake HydroShare client.
    """
    src = _bag_zip(tmp_path / "src.zip", {"mybag/data/contents/a.csv": b"a,b\n1,2\n", "mybag/bagit.txt": b"x"})
    dest = tmp_path / "out" / "case"
    dest.parent.mkdir()
    got = TRITON_SWMM_experiment._fetch_deposit_files(
        "hydroshare", res_identifier="abc", dest=dest, hs=FakeBagHS(src), validate=False
    )
    assert got == dest
    assert (dest / "data" / "contents" / "a.csv").read_bytes() == b"a,b\n1,2\n"
    assert not list(dest.parent.glob("*.zip")), "the downloaded zip must be removed"
    assert not (dest.parent / "mybag").exists(), "the bag root must have been moved to dest"


def test_fetch_deposit_files_refuses_a_bag_with_two_top_level_folders(tmp_path):
    """
    Simulation-bearing because: it reaches the bag refusal through the deposit fetch entry point, over a fake client.
    """
    src = _bag_zip(tmp_path / "src.zip", {"one/x": b"x", "two/y": b"y"})
    dest = tmp_path / "out" / "case"
    dest.parent.mkdir()
    with pytest.raises(ProcessingError) as ei:
        TRITON_SWMM_experiment._fetch_deposit_files(
            "hydroshare", res_identifier="abc", dest=dest, hs=FakeBagHS(src), validate=False
        )
    assert ei.value.operation == "hydroshare_bag_extract"


def test_fetch_deposit_files_never_ready_bag_ends_at_the_env_deadline(tmp_path, monkeypatch):
    """The deadline read from the environment reaches the poll loop through ``_fetch_deposit_files``.

    Simulation-bearing because: it shows the environment deadline reaching the poll loop through the fetch entry point.
    """
    clock = _FakeClock()
    monkeypatch.setattr("hhemt.experiments.time", clock)
    monkeypatch.setenv("HHEMT_HYDROSHARE_BAG_TIMEOUT_S", "2")
    monkeypatch.setattr(TRITON_SWMM_experiment, "_HYDROSHARE_BAG_POLL_INTERVAL_S", 0.5)
    fake = FakeBagHS(None)
    dest = tmp_path / "out" / "case"
    dest.parent.mkdir()
    with pytest.raises(ProcessingError) as ei:
        TRITON_SWMM_experiment._fetch_deposit_files(
            "hydroshare", res_identifier="rid1", dest=dest, hs=fake, validate=False
        )
    assert ei.value.operation == "hydroshare_bag_wait"
    assert "rid1" in str(ei.value.reason) and "Not ready" in str(ei.value.reason)
    assert clock.now == pytest.approx(2.0)
    assert len(fake.session.get_calls) > 1


@pytest.mark.parametrize("bad", ["0", "-5", "soon", "inf", "nan"])
def test_fetch_deposit_files_refuses_a_bad_deadline_before_any_request(tmp_path, monkeypatch, bad):
    """
    Simulation-bearing because: it shows the fetch entry point refusing a bad deadline before its client sends anything.
    """
    monkeypatch.setenv("HHEMT_HYDROSHARE_BAG_TIMEOUT_S", bad)
    fake = FakeBagHS(None)
    with pytest.raises(ConfigurationError) as ei:
        TRITON_SWMM_experiment._fetch_deposit_files(
            "hydroshare", res_identifier="r", dest=tmp_path / "o" / "c", hs=fake, validate=False
        )
    assert "HHEMT_HYDROSHARE_BAG_TIMEOUT_S" in str(ei.value)
    assert fake.session.get_calls == []


def test_connect_to_hydroshare_reads_the_module_level_client_and_tiers(monkeypatch):
    """``_connect_to_hydroshare`` constructs the module's ``HydroShare`` (anonymous first, creds on retry).

    Simulation-bearing because: it drives the HydroShare connect call with the module's client class replaced.
    """
    monkeypatch.setenv("HHEMT_HYDROSHARE_USERNAME", "u")
    monkeypatch.setenv("HHEMT_HYDROSHARE_PASSWORD", "p")
    seen = {"ctors": []}

    class _Anon:
        def resource(self, rid, validate=True):
            raise RuntimeError("403")

        def sign_in(self):
            raise AssertionError("interactive sign-in must not be reached with env credentials")

    class _Auth:
        def resource(self, rid, validate=True):
            return object()

    def _ctor(**kw):
        seen["ctors"].append(kw)
        return _Auth() if kw.get("username") else _Anon()

    monkeypatch.setattr(ex, "HydroShare", _ctor)
    got = TRITON_SWMM_experiment._connect_to_hydroshare("res")
    assert isinstance(got, _Auth)
    assert seen["ctors"] == [{}, {"username": "u", "password": "p"}]

    monkeypatch.setattr(ex, "HydroShare", None)
    with pytest.raises(ProcessingError) as ei:
        TRITON_SWMM_experiment._connect_to_hydroshare("res")
    assert ei.value.operation == "hydroshare_connect"


# --------------------------------------------------------------------------- skew


def test_fetch_remote_registry_degrades_through_the_real_urlopen_and_returns_text(monkeypatch, caplog):
    """The public fetch reads ``urllib.request.urlopen`` at call time (patched here), so both arms still work.

    Simulation-bearing because: it drives the public registry fetch with urlopen replaced.
    """

    def _boom(*_a, **_k):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", _boom)
    with caplog.at_level(logging.INFO):
        assert skew.fetch_remote_registry(timeout=0.1) is None
    assert any(skew._REGISTRY_RAW_URL in r.message for r in caplog.records)

    class _Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"fixes: []\n"

    seen = {}

    def _ok(req, timeout):
        seen["timeout"] = timeout
        seen["url"] = req.full_url
        return _Resp()

    monkeypatch.setattr("urllib.request.urlopen", _ok)
    assert skew.fetch_remote_registry(timeout=0.7) == "fixes: []\n"
    assert seen == {"timeout": 0.7, "url": skew._REGISTRY_RAW_URL}


def test_discover_version_skew_defaults_to_fetch_remote_registry_with_its_timeout(monkeypatch):
    seen = {}

    def _fetch(timeout):
        seen["timeout"] = timeout
        return None

    monkeypatch.setattr(skew, "fetch_remote_registry", _fetch)
    result = skew.discover_version_skew(local_version="0.8.5", timeout=1.25)
    assert seen == {"timeout": 1.25}
    assert result.reachable is False


# --------------------------------------------------------------------------- publishing


def test_zenodo_publish_reads_token_and_base_url_from_the_environment(tmp_path, monkeypatch):
    """``publish`` builds the session from the env credentials and runs the deposit over it, against the env base.

    Simulation-bearing because: it drives the Zenodo publish entry point over a recording session.
    """
    sess = _RecordingSession()
    monkeypatch.setattr(publishing.requests, "Session", lambda: sess)
    monkeypatch.setenv("HHEMT_ZENODO_TOKEN", "tok-1")
    monkeypatch.setenv("HHEMT_ZENODO_BASE_URL", "https://sandbox.example/zen/")
    (tmp_path / "ro-crate-metadata.json").write_text(json.dumps({"@graph": [{"@id": "./", "name": "n"}]}))
    result = publishing._ZenodoTarget().publish(
        deposit=[tmp_path / "ro-crate-metadata.json"], license_spdx="CC0-1.0", software_doi=None, analysis_dir=tmp_path
    )
    assert sess.headers["Authorization"] == "Bearer tok-1"
    assert sess.calls[0][0] == "POST" and sess.calls[0][1] == "https://sandbox.example/zen/api/records"
    assert result["data_doi"] == _RecordingSession.MINTED_DOI


def test_zenodo_publish_without_a_token_refuses_before_a_session_exists(tmp_path, monkeypatch):
    """
    Simulation-bearing because: it shows the Zenodo publish entry point refusing before it opens a session.
    """
    monkeypatch.delenv("HHEMT_ZENODO_TOKEN", raising=False)

    def _no_session():
        raise AssertionError("a session was opened before the token was checked")

    monkeypatch.setattr(publishing.requests, "Session", _no_session)
    with pytest.raises(PublishError) as ei:
        publishing._ZenodoTarget().publish(deposit=[], license_spdx="CC0-1.0", software_doi=None, analysis_dir=tmp_path)
    assert "HHEMT_ZENODO_TOKEN" in ei.value.status


def _fake_hsclient(monkeypatch, resource):
    ctor: dict = {}

    class _HS:
        def __init__(self, username=None, password=None):
            ctor["creds"] = (username, password)

        def create(self):
            return resource

    monkeypatch.setitem(sys.modules, "hsclient", SimpleNamespace(HydroShare=_HS))
    return ctor


def test_hydroshare_publish_connects_with_env_credentials_and_deposits(tmp_path, monkeypatch):
    """
    Simulation-bearing because: it drives the HydroShare publish entry point over a fake client and resource.
    """
    from tests.test_publishing import _FakeResource

    resource = _FakeResource()
    ctor = _fake_hsclient(monkeypatch, resource)
    monkeypatch.setenv("HHEMT_HYDROSHARE_USERNAME", "u")
    monkeypatch.setenv("HHEMT_HYDROSHARE_PASSWORD", "p")
    f = tmp_path / "ro-crate-metadata.json"
    f.write_text("{}")
    result = publishing._HydroShareTarget().publish(
        deposit=[f], license_spdx="CC0-1.0", software_doi=None, analysis_dir=tmp_path
    )
    assert ctor["creds"] == ("u", "p")
    assert resource.uploaded == [str(f)] and resource.public is True
    assert result["target"] == "hydroshare" and result["data_doi"] is None


def test_hydroshare_publish_warns_about_creators_at_the_callers_line(tmp_path, monkeypatch):
    """The unapplied-creators warning is emitted by ``publish`` and attributed to ITS caller (stacklevel kept).

    Simulation-bearing because: it checks which line the HydroShare publish entry point's warning names.
    """
    monkeypatch.delenv("HHEMT_HYDROSHARE_USERNAME", raising=False)
    _fake_hsclient(monkeypatch, None)
    # pytest-admission wraps each launch sink, which puts its own frame between this test and ``publish``. The
    # assertion is about the product's stacklevel, so the wrapper comes off; this call raises before any client exists.
    monkeypatch.setattr(publishing._HydroShareTarget, "publish", inspect.unwrap(publishing._HydroShareTarget.publish))
    with pytest.warns(UserWarning, match="does not apply `creators`") as rec:
        with pytest.raises(PublishError):
            publishing._HydroShareTarget().publish(
                deposit=[], license_spdx="CC0-1.0", software_doi=None, analysis_dir=tmp_path, creators=[{"name": "x"}]
            )
    assert Path(rec[0].filename).resolve() == Path(__file__).resolve()


def test_hydroshare_publish_missing_credentials_refuses_before_the_client(tmp_path, monkeypatch):
    """
    Simulation-bearing because: it shows the HydroShare publish entry point refusing before it builds a client.
    """
    monkeypatch.delenv("HHEMT_HYDROSHARE_USERNAME", raising=False)
    ctor = _fake_hsclient(monkeypatch, None)
    with pytest.raises(PublishError) as ei:
        publishing._HydroShareTarget().publish(
            deposit=[], license_spdx="CC0-1.0", software_doi=None, analysis_dir=tmp_path
        )
    assert "HHEMT_HYDROSHARE_USERNAME" in ei.value.status
    assert "creds" not in ctor


# --------------------------------------------------------------------------- system


def _git(cwd: Path, *a: str) -> None:
    import subprocess

    subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True)


def test_download_tritonswmm_source_clones_the_configured_url_and_checks_out_the_pin(tmp_path):
    """``_download_tritonswmm_source`` hands URL, branch pin and directory from the config to the clone step.

    Simulation-bearing because: it drives the source download against a local bare repository with real git.
    """
    work = tmp_path / "work"
    work.mkdir()
    _git(work, "init", "-q", "-b", "main")
    _git(work, "config", "user.email", "t@t")
    _git(work, "config", "user.name", "t")
    (work / "main.txt").write_text("m")
    _git(work, "add", ".")
    _git(work, "commit", "-q", "-m", "m")
    _git(work, "checkout", "-q", "-b", "pin")
    (work / "pin.txt").write_text("p")
    _git(work, "add", ".")
    _git(work, "commit", "-q", "-m", "p")
    _git(work, "checkout", "-q", "main")
    bare = tmp_path / "remote.git"
    _git(tmp_path, "clone", "--bare", "-q", str(work), str(bare))

    target = tmp_path / "_software" / "triton_pin"
    stub = SimpleNamespace(
        cfg_system=SimpleNamespace(
            TRITONSWMM_software_directory=target, TRITONSWMM_git_URL=str(bare), TRITONSWMM_branch_key="pin"
        ),
        system_config_yaml=tmp_path / "system.yaml",
    )
    TRITONSWMM_system._download_tritonswmm_source(stub, verbose=False)
    assert (target / "pin.txt").exists(), "the configured branch pin was not checked out"


def test_compile_swmm_locked_writes_the_script_then_runs_it(tmp_path, monkeypatch):
    """``_compile_SWMM_locked`` writes ``compile_swmm.sh`` (before running anything) and executes that script.

    Simulation-bearing because: it drives the SWMM compile step with the script execution replaced.
    """
    import hhemt.system as system_mod

    seen: list = []

    def _fake_run(cmd, stdout=None, stderr=None, **kwargs):
        script = tmp_path / "compile_swmm.sh"
        seen.append((list(cmd), script.exists(), script.read_text() if script.exists() else None))
        if stdout is not None:
            stdout.write("script finished\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(system_mod.subprocess, "run", _fake_run)
    fake = _fake_swmm_self(tmp_path, "gompi/14.2.0_5.0.7")
    TRITONSWMM_system._compile_SWMM_locked(
        fake,
        recompile_if_already_done_successfully=True,
        redownload_swmm_if_exists=False,
        verbose=False,
        build_dir=tmp_path,
    )
    assert len(seen) == 1
    cmd, existed, text = seen[0]
    assert existed and any("compile_swmm.sh" in str(c) for c in cmd)
    assert "module purge" in text
    assert (
        text
        == TRITONSWMM_system._write_swmm_compile_script(fake, tmp_path, redownload_swmm_if_exists=False).read_text()
    )


def test_compile_swmm_locked_skips_when_already_compiled(tmp_path, monkeypatch):
    """
    Simulation-bearing because: it shows the SWMM compile step starting no process when the build exists.
    """
    import hhemt.system as system_mod

    monkeypatch.setattr(system_mod.subprocess, "run", lambda *a, **k: pytest.fail("a process was started"))
    fake = _fake_swmm_self(tmp_path, None)
    TRITONSWMM_system._compile_SWMM_locked(
        fake,
        recompile_if_already_done_successfully=False,
        redownload_swmm_if_exists=False,
        verbose=False,
        build_dir=tmp_path,
    )
    assert not (tmp_path / "compile_swmm.sh").exists()


# --------------------------------------------------------------------------- workflow


def test_run_snakemake_local_result_dict_for_exit_1_and_0(tmp_path, monkeypatch):
    """
    Simulation-bearing because: it drives the local Snakemake run with the process call replaced.
    """
    log_text = _log(_block("c_run_tritonswmm", 7))

    def fake_run(cmd, cwd, stdout, stderr, text, check):
        stdout.write(log_text if fake_run.returncode else "Workflow finished\n")
        return SimpleNamespace(returncode=fake_run.returncode)

    monkeypatch.setattr(workflow.subprocess, "run", fake_run)
    analysis_dir = tmp_path / "analysis"
    (analysis_dir / "logs").mkdir(parents=True)
    stub = SimpleNamespace(
        analysis_paths=SimpleNamespace(analysis_dir=analysis_dir, analysis_log_directory=analysis_dir / "logs"),
        cfg_analysis=SimpleNamespace(local_cpu_cores_for_workflow=1),
        generate_snakemake_config=lambda mode: {},
        write_snakemake_config=lambda config, mode: analysis_dir / "profile",
        _get_snakemake_base_cmd=lambda: ["snakemake"],
        _pre_snakemake_invocation_guards=lambda *a, **k: None,
    )
    snakefile = analysis_dir / "Snakefile"

    fake_run.returncode = 1
    failed = workflow.SnakemakeWorkflowBuilder.run_snakemake_local(stub, snakefile, verbose=False)
    assert failed["success"] is False and failed["mode"] == "local" and failed["job_id"] is None
    assert failed["snakefile_path"] == snakefile
    assert "Error in rule c_run_tritonswmm:" in failed["message"] and "return code 1" in failed["message"]
    assert set(failed) == {"success", "mode", "snakefile_path", "job_id", "message", "snakemake_logfile"}

    fake_run.returncode = 0
    ok = workflow.SnakemakeWorkflowBuilder.run_snakemake_local(stub, snakefile, verbose=False)
    assert ok["success"] is True and ok["message"] == "Workflow completed successfully"
    assert ok["snakemake_logfile"] == failed["snakemake_logfile"]
    assert set(ok) == set(failed)


# --------------------------------------------------------------------------- sensitivity


@pytest.mark.parametrize("case", sorted(_STALE_MASTERS))
def test_sensitivity_render_report_refuses_a_stale_master_before_the_snakefile_check(tmp_path, monkeypatch, case):
    """
    Simulation-bearing because: it drives the sensitivity report render entry point up to its stale-figure refusal.
    """
    stand_in = _stale_master(tmp_path, monkeypatch, _STALE_MASTERS[case])
    with pytest.raises(StalePlotsError):
        TRITONSWMM_sensitivity_analysis.render_report(stand_in)


def test_sensitivity_render_report_declared_stale_continues_to_the_snakefile_check(tmp_path, monkeypatch):
    """
    Simulation-bearing because: it drives the sensitivity report render entry point past a declared stale figure.
    """
    from tests.test_sensitivity_render_report_refuses_stale_plots import _ReachedSnakefileCheck

    stand_in = _stale_master(tmp_path, monkeypatch, _STALE_MASTERS["only_a_per_member_figure_from_another_build"])
    with pytest.raises(_ReachedSnakefileCheck):
        TRITONSWMM_sensitivity_analysis.render_report(stand_in, declare_stale_plots=True)


def test_sensitivity_render_report_reprocess_refuses_a_stale_master(tmp_path, monkeypatch):
    """
    Simulation-bearing because: it drives the reprocess arm of the sensitivity report render up to its refusal.
    """
    from tests.test_sensitivity_render_report_reprocess_refuses_stale_plots import _OTHER_SHA

    stand_in = _reprocess_master(tmp_path, monkeypatch, _OTHER_SHA)
    with pytest.raises(StalePlotsError):
        TRITONSWMM_sensitivity_analysis.render_report(stand_in, reprocess=True)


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


# --------------------------------------------------------------------------- suite runner


def test_main_refuses_complement_and_chunk_without_a_run_dir(tmp_path):
    """
    Simulation-bearing because: it drives the suite runner's command entry point, which can start pytest children.
    """
    for argv in (["--complement", "--toolkit", str(tmp_path)], ["--chunk", "0", "--toolkit", str(tmp_path)]):
        with pytest.raises(SystemExit) as raised:
            R.main(argv)
        assert "requires --run-dir" in str(raised.value.code)


def test_main_complement_refuses_a_run_without_a_declared_complement_and_writes_nothing(tmp_path):
    """
    Simulation-bearing because: it drives the complement verb through the runner entry point up to its refusal.
    """
    run_dir = _run_dir(tmp_path, declared=[])
    before = (run_dir / "manifest.json").read_bytes()
    with pytest.raises(SystemExit) as raised:
        R.main(_complement_args(run_dir))
    assert raised.value.code not in (0, None)
    assert (run_dir / "manifest.json").read_bytes() == before


def test_main_complement_appends_the_chunk_then_runs_it(tmp_path, monkeypatch):
    """``complement`` runs the chunk it just appended: ``args.chunk`` is that id and its count is persisted.

    Simulation-bearing because: it drives the complement verb through the runner entry point with run_chunk replaced.
    """
    run_dir = _run_dir(tmp_path, declared=["t.py::a"])
    ran: list[int] = []
    monkeypatch.setattr(R, "run_chunk", lambda a: ran.append(a.chunk) or 0)
    assert R.main(_complement_args(run_dir)) == 0
    assert ran == [1]
    assert (run_dir / "chunk_count").read_text().strip() == "2"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["chunks"][1]["covers"] == "complement" and manifest["chunks"][1]["workers"] == 1


def test_main_select_files_refusal_comes_from_plan_before_the_warm(tmp_path, monkeypatch):
    """
    Simulation-bearing because: it drives the planning verb through the runner entry point up to its selection refusal.
    """
    monkeypatch.setattr(R, "_sha_and_dirty", lambda repo: pytest.fail("plan went past the selection read"))
    monkeypatch.setattr(R, "warm", lambda *a, **k: pytest.fail("plan warmed before reading the selection"))
    with pytest.raises(SystemExit) as raised:
        R.main(
            ["--toolkit", str(tmp_path), "--runs-root", str(tmp_path / "r"), "--select-files", str(tmp_path / "no.txt")]
        )
    assert "is not a file" in str(raised.value)


def test_plan_passes_the_selected_ids_to_the_duration_table(tmp_path, monkeypatch):
    """
    Simulation-bearing because: it drives the suite planner with its warm and collection steps replaced.
    """
    from hhemt.suite import partition as P

    seen: list[object] = []
    monkeypatch.setattr(R, "_sha_and_dirty", lambda repo: ("a" * 40, False))
    monkeypatch.setattr(R, "warm", lambda *a, **k: None)
    monkeypatch.setattr(R, "_compile_precondition", lambda *a, **k: {})
    monkeypatch.setattr(R, "_file_durations", lambda d, only=None: seen.append(only) or {"x": 1.0})
    monkeypatch.setattr(R, "collect", lambda repo, py, tier="all": (["t.py::a"], {"t.py::a": []}, {}, []))
    built: list[dict] = []
    monkeypatch.setattr(
        P, "build_manifest", lambda **k: built.append(k) or {"chunk_count": 1, "chunks": [], "run_id": k["run_id"]}
    )
    monkeypatch.setattr(P, "write_manifest", lambda m, d: Path(d).mkdir(parents=True, exist_ok=True))
    import hhemt.suite as S

    monkeypatch.setattr(S, "write_version_expectation", lambda *a, **k: None)
    monkeypatch.setattr(S, "verify_version_conformance", lambda *a, **k: ("MATCH", {}))
    monkeypatch.setattr("hhemt.cache.paths.tier_address_for", lambda repo: "addr")
    for tier in ("compile_tier", "all"):
        args = R.build_parser().parse_args(
            ["--toolkit", str(tmp_path), "--runs-root", str(tmp_path / tier), "--durations-from", str(tmp_path)]
        )
        args.select_tier = tier
        args.warm_performed_externally = False
        R.plan(args)
    assert seen == [{"t.py::a"}, None]
    assert [k["durations"] for k in built] == [{"x": 1.0}, {"x": 1.0}]
    # no --durations-from: the table is not read and the plan carries None
    seen.clear()
    built.clear()
    args = R.build_parser().parse_args(["--toolkit", str(tmp_path), "--runs-root", str(tmp_path / "n")])
    args.select_tier = "all"
    args.warm_performed_externally = False
    R.plan(args)
    assert seen == [] and built[0]["durations"] is None


@pytest.mark.parametrize(("own", "expected_n"), [(1, False), (None, True)])
def test_run_chunk_builds_the_command_from_the_chunks_own_workers(tmp_path, monkeypatch, own, expected_n):
    """
    Simulation-bearing because: it drives the chunk runner with the pytest child replaced.
    """
    repo, ids = _stand_in_repo(tmp_path, ("a",))
    run_dir = tmp_path / "run"
    (run_dir / "chunks").mkdir(parents=True)
    (run_dir / "chunks" / "00.txt").write_text(ids[0] + "\n")
    chunk = {"chunk_id": 0, "kind": "heavy", "files": ["test_a.py"], "node_ids": ids}
    if own is not None:
        chunk["workers"] = own
    (run_dir / "manifest.json").write_text(
        json.dumps({"run_id": "tl", "chunk_count": 1, "chunk_workers": 8, "chunks": [chunk]})
    )
    seen: list[list[str]] = []
    monkeypatch.setattr(R, "_run_pytest_child", lambda cmd, cwd, env, **kw: seen.append(cmd) or 0)
    ns = argparse.Namespace(run_dir=str(run_dir), chunk=0, n_chunks=None, toolkit=str(repo), python=sys.executable)
    R.run_chunk(ns)
    cmd = seen[0]
    assert ("-n" in cmd and "--dist" in cmd) is expected_n
    if expected_n:
        assert cmd[cmd.index("-n") + 1] == "8"
