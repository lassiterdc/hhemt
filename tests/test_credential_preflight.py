"""The credential pre-flight: its target and expiry refusals, its fail-not-skip variable and its resource bound.

Every test here is synthetic: the transport is a recorder that answers a canned status, and no test reads a real
credential or reaches a network. The recorder is also how the tests prove that a refused target or a missing credential
makes no call at all.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import tomllib
from pathlib import Path

import pytest

from scripts.ci import credential_preflight as cp

pytestmark = pytest.mark.contract("credential-preflight")
pytest_plugins = ["pytester"]

_REPO = Path(__file__).resolve().parents[1]
_TOKEN = "zenodo-token-do-not-print"
_PASSWORD = "hydroshare-password-do-not-print"
_TODAY = dt.date(2027, 3, 1)

_RESOURCE = "0" * 32
_RESOURCE_SHA = hashlib.sha256(_RESOURCE.encode()).hexdigest()

_GOOD_ENV = {
    cp.ZENODO_BASE_ENV: "https://sandbox.zenodo.org",
    cp.ZENODO_TOKEN_ENV: _TOKEN,
    cp.HYDROSHARE_USER_ENV: "test-account",
    cp.HYDROSHARE_PASSWORD_ENV: _PASSWORD,
    cp.HYDROSHARE_RESOURCE_ENV: _RESOURCE,
}


def _expiry(zenodo: str = "2027-12-31", hydroshare: str = "2027-12-31", window: object = 14) -> dict:
    return {
        "warning_window_days": window,
        "stores": ["repository secrets", "protected credentials file"],
        "hydroshare_test_resource": {"authorized_sha256": _RESOURCE_SHA},
        "credentials": {
            "zenodo-sandbox-token": {"service": "zenodo", "env": cp.ZENODO_TOKEN_ENV, "expires": zenodo},
            "hydroshare-test-account": {
                "service": "hydroshare",
                "env": cp.HYDROSHARE_PASSWORD_ENV,
                "expires": hydroshare,
            },
        },
    }


class _Recorder:
    """A transport that records every call and answers a canned status; it never reaches a network."""

    def __init__(self, status: int | Exception = 200) -> None:
        self.status = status
        self.calls: list[tuple[str, dict[str, str]]] = []

    def __call__(self, url: str, headers) -> int:
        self.calls.append((url, dict(headers)))
        if isinstance(self.status, Exception):
            raise self.status
        return self.status


def _codes(findings: list[cp.Finding], *, fatal: bool | None = None) -> list[str]:
    return [f.code for f in findings if fatal is None or f.fatal is fatal]


@pytest.mark.parametrize(
    "base",
    [
        "https://zenodo.org",
        "https://zenodo.org/",
        "http://zenodo.org",
        "https://www.zenodo.org/api",
        "HTTPS://ZENODO.ORG",
    ],
)
def test_the_production_zenodo_host_is_refused_in_every_spelling(base):
    findings = cp.refuse_production({cp.ZENODO_BASE_ENV: base})
    assert _codes(findings) == ["production-zenodo-host"]


@pytest.mark.parametrize("override", ["1", "true", "yes"])
def test_the_production_override_is_refused_even_against_the_sandbox(override):
    env = {cp.ZENODO_BASE_ENV: "https://sandbox.zenodo.org", cp.PRODUCTION_OVERRIDE_ENV: override}
    assert _codes(cp.refuse_production(env)) == ["production-override-set"]


@pytest.mark.parametrize("override", ["", "0"])
def test_an_absent_or_zero_production_override_is_not_an_override(override):
    env = {cp.ZENODO_BASE_ENV: "https://sandbox.zenodo.org", cp.PRODUCTION_OVERRIDE_ENV: override}
    assert cp.refuse_production(env) == []


def test_an_unset_base_url_is_refused_because_the_publish_code_defaults_to_production():
    assert _codes(cp.refuse_production({})) == ["zenodo-base-url-unset"]


@pytest.mark.parametrize(
    "base",
    [
        "https://sandbox.zenodo.org.attacker.example",
        "https://attacker.example/sandbox.zenodo.org",
        "http://sandbox.zenodo.org",
        "https://zenodo.example.org",
    ],
)
def test_only_https_sandbox_zenodo_is_accepted_as_a_target(base):
    assert _codes(cp.refuse_production({cp.ZENODO_BASE_ENV: base})) == ["zenodo-host-not-sandbox"]


def test_the_sandbox_target_passes():
    assert cp.refuse_production({cp.ZENODO_BASE_ENV: "https://sandbox.zenodo.org/"}) == []


def test_an_unset_expiry_fails_closed_and_names_the_credential():
    findings = cp.check_expiry(_expiry(zenodo="", hydroshare="2027-12-31"), _TODAY)
    assert _codes(findings, fatal=True) == ["credential-expiry-unset"]
    assert "zenodo-sandbox-token" in findings[0].message


def test_a_malformed_expiry_fails_closed():
    assert _codes(cp.check_expiry(_expiry(zenodo="next spring"), _TODAY), fatal=True) == ["credential-expiry-invalid"]


def test_an_expired_credential_fails_and_the_expiry_day_itself_counts_as_expired():
    assert _codes(cp.check_expiry(_expiry(zenodo="2027-02-28"), _TODAY), fatal=True) == ["credential-expired"]
    assert _codes(cp.check_expiry(_expiry(zenodo=_TODAY.isoformat()), _TODAY), fatal=True) == ["credential-expired"]


def test_the_notice_names_the_credential_and_both_stores_and_does_not_fail_the_job():
    findings = cp.check_expiry(_expiry(zenodo=(_TODAY + dt.timedelta(days=10)).isoformat()), _TODAY)
    assert _codes(findings) == ["credential-near-expiry"]
    notice = findings[0]
    assert notice.fatal is False
    assert "zenodo-sandbox-token" in notice.message
    assert "repository secrets" in notice.message
    assert "protected credentials file" in notice.message
    assert notice.render().startswith("NOTICE credential-near-expiry")


def test_the_warning_window_is_a_calendar_day_count_with_a_sharp_edge():
    inside = cp.check_expiry(_expiry(zenodo=(_TODAY + dt.timedelta(days=14)).isoformat()), _TODAY)
    outside = cp.check_expiry(_expiry(zenodo=(_TODAY + dt.timedelta(days=15)).isoformat()), _TODAY)
    assert _codes(inside) == ["credential-near-expiry"]
    assert outside == []


@pytest.mark.parametrize("window", [0, -3, "14", None, True])
def test_a_missing_or_invalid_warning_window_fails_closed(window):
    assert "warning-window-invalid" in _codes(cp.check_expiry(_expiry(window=window), _TODAY), fatal=True)


@pytest.mark.parametrize("missing", ["zenodo-sandbox-token", "hydroshare-test-account"])
def test_a_missing_credential_entry_fails_closed_and_is_named(missing):
    expiry = _expiry()
    del expiry["credentials"][missing]
    findings = cp.check_expiry(expiry, _TODAY)
    assert _codes(findings, fatal=True) == ["credential-expiry-missing"]
    assert missing in findings[0].message


def test_an_expiry_file_with_no_credential_names_both_entries():
    findings = cp.check_expiry({"warning_window_days": 14, "credentials": {}}, _TODAY)
    assert _codes(findings, fatal=True) == ["credential-expiry-missing", "credential-expiry-missing"]


def test_an_unset_resource_authorization_fails_closed_and_stops_before_any_call():
    expiry = _expiry()
    expiry["hydroshare_test_resource"] = {"authorized_sha256": ""}
    transport = _Recorder()
    findings = cp.run_check(_GOOD_ENV, expiry, _TODAY, transport)
    assert _codes(findings, fatal=True) == ["hydroshare-resource-unauthorized"]
    assert transport.calls == []


def test_a_resource_the_file_does_not_authorize_is_refused_and_the_id_is_never_printed():
    env = {**_GOOD_ENV, cp.HYDROSHARE_RESOURCE_ENV: "f" * 32}
    transport = _Recorder()
    findings = cp.run_check(env, _expiry(), _TODAY, transport)
    assert _codes(findings, fatal=True) == ["hydroshare-resource-not-authorized"]
    assert "f" * 32 not in findings[0].render()
    assert transport.calls == []


def test_the_authorized_resource_passes_and_the_digest_is_case_insensitive():
    expiry = _expiry()
    expiry["hydroshare_test_resource"] = {"authorized_sha256": _RESOURCE_SHA.upper()}
    assert cp.authorize_hydroshare_resource(_GOOD_ENV, expiry) == []


def test_the_committed_file_authorizes_no_resource_until_the_developer_sets_one():
    data = tomllib.loads((_REPO / "tests" / "credential_expiry.toml").read_text(encoding="utf-8"))
    digest = data["hydroshare_test_resource"]["authorized_sha256"]
    assert digest == "" or len(digest) == 64 and int(digest, 16) >= 0


def test_the_committed_expiry_file_holds_no_secret_and_names_the_protected_credentials_file_and_a_fourteen_day_window():
    data = tomllib.loads((_REPO / "tests" / "credential_expiry.toml").read_text(encoding="utf-8"))
    assert data["warning_window_days"] == 14
    stores = " ".join(data["stores"])
    assert "protected credentials file" in stores
    assert "repository secrets" not in stores, (
        "the hosted credentialed workflow is retired; no job reads repository secrets"
    )
    assert data["credentials"], "the file records at least one credential"
    for name, row in data["credentials"].items():
        assert set(row) == {"service", "env", "expires"}, f"{name} carries a field beyond service, env and expires"
        assert row["expires"] == "" or dt.date.fromisoformat(row["expires"])


def test_a_missing_credential_is_named_and_no_call_is_made():
    transport = _Recorder()
    env = {k: v for k, v in _GOOD_ENV.items() if k != cp.ZENODO_TOKEN_ENV}
    findings = cp.run_check(env, _expiry(), _TODAY, transport)
    assert _codes(findings, fatal=True) == ["credential-missing"]
    assert cp.ZENODO_TOKEN_ENV in findings[0].message
    assert transport.calls == []


def test_a_blank_credential_counts_as_missing():
    env = {**_GOOD_ENV, cp.HYDROSHARE_PASSWORD_ENV: "   "}
    assert _codes(cp.run_check(env, _expiry(), _TODAY, _Recorder()), fatal=True) == ["credential-missing"]


@pytest.mark.parametrize(
    "bad_env",
    [
        {cp.ZENODO_BASE_ENV: "https://zenodo.org"},
        {cp.PRODUCTION_OVERRIDE_ENV: "1"},
    ],
)
def test_a_refused_target_receives_no_credential(bad_env):
    transport = _Recorder()
    findings = cp.run_check({**_GOOD_ENV, **bad_env}, _expiry(), _TODAY, transport)
    assert _codes(findings, fatal=True)
    assert transport.calls == []


def test_an_expired_credential_stops_the_run_before_any_call():
    transport = _Recorder()
    findings = cp.run_check(_GOOD_ENV, _expiry(zenodo="2027-01-01"), _TODAY, transport)
    assert _codes(findings, fatal=True) == ["credential-expired"]
    assert transport.calls == []


def test_a_clean_run_makes_exactly_one_read_only_authenticated_call_per_service():
    transport = _Recorder()
    findings = cp.run_check(_GOOD_ENV, _expiry(), _TODAY, transport)
    assert findings == []
    urls = [url for url, _ in transport.calls]
    assert urls == [
        "https://sandbox.zenodo.org/api/deposit/depositions?size=1",
        cp.HYDROSHARE_USER_INFO,
    ]
    assert transport.calls[0][1]["Authorization"] == f"Bearer {_TOKEN}"
    assert transport.calls[1][1]["Authorization"].startswith("Basic ")


def test_the_real_transport_issues_only_a_get_through_an_opener_that_follows_no_redirect(monkeypatch):
    seen: list[tuple[str, tuple]] = []

    class _Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class _Opener:
        def open(self, request, timeout):
            seen.append((request.get_method(), ()))
            return _Response()

    def fake_build_opener(*handlers):
        seen.append(("handlers", handlers))
        return _Opener()

    monkeypatch.setattr(cp.urllib.request, "build_opener", fake_build_opener)
    assert cp.urllib_transport("https://sandbox.zenodo.org/api/deposit/depositions?size=1", {}) == 200
    assert seen == [("handlers", (cp._NoRedirect,)), ("GET", ())]


def test_the_redirect_handler_declines_every_redirect():
    request = cp.urllib.request.Request("https://sandbox.zenodo.org/a", headers={"Authorization": "Bearer x"})
    handler = cp._NoRedirect()
    assert handler.redirect_request(request, None, 302, "Found", {}, "https://attacker.example/") is None


@pytest.mark.parametrize("status", [301, 302, 307])
def test_a_redirect_answer_is_a_named_failure(status):
    findings = cp.run_check(_GOOD_ENV, _expiry(), _TODAY, _Recorder(status))
    assert _codes(findings, fatal=True) == ["preflight-redirect-refused", "preflight-redirect-refused"]


def test_a_transport_failure_reports_only_the_exception_type_never_its_message():
    leaky = RuntimeError(f"Authorization: Bearer {_TOKEN}")
    findings = cp.run_check(_GOOD_ENV, _expiry(), _TODAY, _Recorder(leaky))
    assert _codes(findings, fatal=True) == ["preflight-unreachable", "preflight-unreachable"]
    assert all(_TOKEN not in f.render() for f in findings)
    assert all("RuntimeError" in f.message for f in findings)


@pytest.mark.parametrize("status", [401, 403, 500])
def test_a_rejected_credential_is_named_by_service(status):
    findings = cp.run_check(_GOOD_ENV, _expiry(), _TODAY, _Recorder(status))
    assert _codes(findings, fatal=True) == ["credential-rejected", "credential-rejected"]
    assert [f.message.split(":")[0] for f in findings] == ["zenodo", "hydroshare"]


def test_an_unreachable_service_is_a_named_failure_not_a_pass():
    findings = cp.run_check(_GOOD_ENV, _expiry(), _TODAY, _Recorder(ConnectionError("down")))
    assert _codes(findings, fatal=True) == ["preflight-unreachable", "preflight-unreachable"]


def _toml(zenodo: str, hydroshare: str) -> str:
    return (
        "warning_window_days = 14\n"
        f'[credentials.zenodo-sandbox-token]\nservice = "zenodo"\nenv = "X"\nexpires = "{zenodo}"\n'
        f'[credentials.hydroshare-test-account]\nservice = "hydroshare"\nenv = "Y"\nexpires = "{hydroshare}"\n'
        f'[hydroshare_test_resource]\nauthorized_sha256 = "{_RESOURCE_SHA}"\n'
    )


def test_the_command_exits_nonzero_on_a_failure_and_prints_no_secret(tmp_path, monkeypatch, capsys):
    expiry = tmp_path / "expiry.toml"
    expiry.write_text(
        _toml("2027-01-01", "2027-01-01"),
        encoding="utf-8",
    )
    for key, value in {**_GOOD_ENV, cp.ZENODO_BASE_ENV: "https://zenodo.org"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(cp, "urllib_transport", _Recorder())
    assert cp.main(["check", "--expiry", str(expiry), "--today", "2027-03-01"]) == 1
    out = capsys.readouterr().out
    assert "production-zenodo-host" in out
    assert "credential-expired" in out
    assert _TOKEN not in out
    assert _PASSWORD not in out


def test_the_command_exits_zero_and_prints_the_notice_for_a_run_inside_the_window(tmp_path, monkeypatch, capsys):
    expiry = tmp_path / "expiry.toml"
    expiry.write_text(
        _toml("2027-03-11", "2027-12-31"),
        encoding="utf-8",
    )
    for key, value in _GOOD_ENV.items():
        monkeypatch.setenv(key, value)
    recorder = _Recorder()
    monkeypatch.setattr(cp, "urllib_transport", recorder)
    assert cp.main(["check", "--expiry", str(expiry), "--today", "2027-03-01"]) == 0
    out = capsys.readouterr().out
    assert "NOTICE credential-near-expiry" in out
    assert len(recorder.calls) == 2
    assert _TOKEN not in out


_INNER_MODULE = """
import pytest

pytestmark = pytest.mark.publish_e2e


def test_skips_by_call():
    pytest.skip("missing HHEMT_ZENODO_TOKEN")


@pytest.mark.skipif(True, reason="missing HHEMT_HYDROSHARE_PASSWORD")
def test_skips_by_mark():
    pass


@pytest.mark.xfail(reason="known")
def test_expected_failure():
    assert False


def test_runs():
    pass
"""

_INNER_UNMARKED = """
import pytest


def test_unrelated_skip():
    pytest.skip("not credential gated")
"""


def _inner_run(pytester, monkeypatch):
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    pytester.makeini("[pytest]\nmarkers =\n    publish_e2e: credential gated\n")
    pytester.makeconftest("from tests.conftest import pytest_runtest_makereport  # noqa: F401\n")
    pytester.makepyfile(test_gated=_INNER_MODULE, test_other=_INNER_UNMARKED)
    return pytester.runpytest("-p", "no:cacheprovider")


def test_the_variable_turns_every_credential_skip_of_a_gated_test_into_a_failure(pytester, monkeypatch):
    monkeypatch.setenv(cp.FAIL_NOT_SKIP_ENV, "1")
    result = _inner_run(pytester, monkeypatch)
    result.assert_outcomes(passed=1, failed=1, errors=1, xfailed=1, skipped=1)
    result.stdout.fnmatch_lines(["*credential-gated test skipped inside the credentialed job: *missing HHEMT_*"])


def test_without_the_variable_the_same_skips_stay_skips(pytester, monkeypatch):
    monkeypatch.delenv(cp.FAIL_NOT_SKIP_ENV, raising=False)
    result = _inner_run(pytester, monkeypatch)
    result.assert_outcomes(passed=1, failed=0, xfailed=1, skipped=3)


_INNER_HYDROSHARE = """
import pathlib
import pytest

pytestmark = pytest.mark.publish_e2e


def test_clears_the_resource():
    pathlib.Path("ran").write_text("x")
"""


def _hydroshare_inner(pytester, monkeypatch, tmp_path, authorized: str):
    registry = tmp_path / "registry.toml"
    registry.write_text(f'[hydroshare_test_resource]\nauthorized_sha256 = "{authorized}"\n', encoding="utf-8")
    monkeypatch.setattr(cp, "EXPIRY_FILE", registry)
    monkeypatch.setenv(cp.FAIL_NOT_SKIP_ENV, "1")
    monkeypatch.setenv(cp.HYDROSHARE_RESOURCE_ENV, _RESOURCE)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    pytester.makeini("[pytest]\nmarkers =\n    publish_e2e: credential gated\n")
    pytester.makeconftest("from tests.conftest import pytest_runtest_makereport, pytest_runtest_setup  # noqa: F401\n")
    pytester.makepyfile(test_hydroshare_inner=_INNER_HYDROSHARE)
    return pytester.runpytest("-p", "no:cacheprovider")


def test_the_destructive_hydroshare_test_never_starts_against_an_unauthorized_resource(pytester, monkeypatch, tmp_path):
    for authorized in ("", "a" * 64):
        result = _hydroshare_inner(pytester, monkeypatch, tmp_path, authorized)
        result.assert_outcomes(errors=1)
        assert not (pytester.path / "ran").exists()


def test_the_hydroshare_test_runs_against_the_authorized_resource(pytester, monkeypatch, tmp_path):
    result = _hydroshare_inner(pytester, monkeypatch, tmp_path, _RESOURCE_SHA)
    result.assert_outcomes(passed=1)
    assert (pytester.path / "ran").exists()
