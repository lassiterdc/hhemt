"""Pre-flight and result record of the credentialed job (`.github/workflows/credentialed.yml`).

`check` runs before any credential-gated test and fails closed. In order, it

1. refuses a Zenodo target that is not the sandbox, and the production override, before a token is sent anywhere;
2. reads `tests/credential_expiry.toml` and names every credential whose expiry is unset, malformed or passed, and
   prints a `credential-near-expiry` notice for each one inside the warning window;
3. requires every credential variable to be present and non-empty;
4. makes one authenticated read-only call per service (`GET`, nothing is created, changed or deleted).

Steps 3 and 4 run only when steps 1 and 2 found no failure, so a bad target never receives a credential.
`record` writes the result artifact; it names the commit the job ran, so a release gate can refuse a result from any
other commit. A credential value is never printed, logged or written.

The module reads no file outside the paths it is given and sends nothing anywhere unless `check` reaches step 4.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

ZENODO_BASE_ENV = "HHEMT_ZENODO_BASE_URL"
PRODUCTION_OVERRIDE_ENV = "HHEMT_E2E_ALLOW_PRODUCTION"
ZENODO_TOKEN_ENV = "HHEMT_ZENODO_TOKEN"
HYDROSHARE_USER_ENV = "HHEMT_HYDROSHARE_USERNAME"
HYDROSHARE_PASSWORD_ENV = "HHEMT_HYDROSHARE_PASSWORD"
HYDROSHARE_RESOURCE_ENV = "HHEMT_E2E_HYDROSHARE_RESOURCE"
FAIL_NOT_SKIP_ENV = "HHEMT_CREDENTIALED_FAIL_NOT_SKIP"

SANDBOX_HOST = "sandbox.zenodo.org"
PRODUCTION_ZENODO_HOSTS = frozenset({"zenodo.org", "www.zenodo.org"})
HYDROSHARE_USER_INFO = "https://www.hydroshare.org/hsapi/userInfo/"
REQUEST_TIMEOUT_S = 30
REQUIRED_CREDENTIALS = ("zenodo-sandbox-token", "hydroshare-test-account")

EXPIRY_FILE = Path(__file__).resolve().parents[2] / "tests" / "credential_expiry.toml"

# A transport takes a URL and request headers and returns the HTTP status. The real one reads only.
Transport = Callable[[str, Mapping[str, str]], int]


@dataclass(frozen=True)
class Finding:
    """One named outcome of the pre-flight. A `fatal` finding fails the job; a notice does not."""

    code: str
    message: str
    fatal: bool = True

    def render(self) -> str:
        label = "FAIL" if self.fatal else "NOTICE"
        return f"{label} {self.code}: {self.message}"


def refuse_production(env: Mapping[str, str]) -> list[Finding]:
    """Fail unless the Zenodo target is `https://sandbox.zenodo.org` and the production override is absent.

    An unset base URL is the production default of the publish code, so it fails too.
    """
    findings: list[Finding] = []
    override = env.get(PRODUCTION_OVERRIDE_ENV, "").strip()
    if override and override != "0":
        findings.append(
            Finding(
                "production-override-set",
                f"{PRODUCTION_OVERRIDE_ENV} is set; the credentialed job never runs with the production override",
            )
        )
    base = env.get(ZENODO_BASE_ENV, "").strip()
    if not base:
        findings.append(
            Finding(
                "zenodo-base-url-unset",
                f"{ZENODO_BASE_ENV} is unset and the publish code then defaults to production Zenodo; "
                f"set it to https://{SANDBOX_HOST}",
            )
        )
        return findings
    parsed = urlparse(base)
    host = (parsed.hostname or "").lower()
    if host in PRODUCTION_ZENODO_HOSTS:
        findings.append(
            Finding("production-zenodo-host", f"{ZENODO_BASE_ENV} names production Zenodo ({host}); refused")
        )
    elif host != SANDBOX_HOST or parsed.scheme != "https":
        findings.append(
            Finding(
                "zenodo-host-not-sandbox",
                f"{ZENODO_BASE_ENV} must be https://{SANDBOX_HOST}, got scheme {parsed.scheme!r} host {host!r}",
            )
        )
    return findings


def check_expiry(expiry: Mapping[str, object], today: dt.date) -> list[Finding]:
    """Name every credential whose expiry is unset, malformed or reached, and every one inside the warning window.

    A credential is valid through the day before its `expires` date. A missing or invalid warning window fails.
    """
    findings: list[Finding] = []
    window = expiry.get("warning_window_days")
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        findings.append(
            Finding("warning-window-invalid", f"warning_window_days must be a positive integer, got {window!r}")
        )
        window = 0
    credentials = expiry.get("credentials")
    if not isinstance(credentials, Mapping):
        credentials = {}
    findings += [
        Finding("credential-expiry-missing", f"{name}: the expiry file records no entry for this credential.")
        for name in REQUIRED_CREDENTIALS
        if name not in credentials
    ]
    stores = expiry.get("stores")
    refresh = f" Refresh both stores: {'; '.join(map(str, stores))}." if isinstance(stores, list) and stores else ""
    for name, row in credentials.items():
        raw = row.get("expires") if isinstance(row, Mapping) else None
        if not isinstance(raw, str) or not raw.strip():
            findings.append(
                Finding(
                    "credential-expiry-unset",
                    f"{name}: no expiry date is recorded; the developer sets it at credential setup.",
                )
            )
            continue
        try:
            expires = dt.date.fromisoformat(raw.strip())
        except ValueError:
            findings.append(Finding("credential-expiry-invalid", f"{name}: {raw!r} is not a YYYY-MM-DD date."))
            continue
        days_left = (expires - today).days
        if days_left <= 0:
            findings.append(Finding("credential-expired", f"{name}: expired {raw.strip()}.{refresh}"))
        elif days_left <= window:
            findings.append(
                Finding(
                    "credential-near-expiry",
                    f"{name}: expires {raw.strip()}, {days_left} day(s) left of a {window}-day window.{refresh}",
                    fatal=False,
                )
            )
    return findings


def check_credentials_present(env: Mapping[str, str]) -> list[Finding]:
    """Name every credential variable that is absent or empty."""
    required = (ZENODO_TOKEN_ENV, HYDROSHARE_USER_ENV, HYDROSHARE_PASSWORD_ENV, HYDROSHARE_RESOURCE_ENV)
    return [
        Finding("credential-missing", f"{name} is absent or empty")
        for name in required
        if not env.get(name, "").strip()
    ]


def authorize_hydroshare_resource(env: Mapping[str, str], expiry: Mapping[str, object] | None = None) -> list[Finding]:
    """Fail unless the configured HydroShare resource is the one the committed expiry file authorizes.

    The credential-gated HydroShare test deletes every file of its resource, so the resource must be a private one made
    only for this test. The file holds the SHA-256 of that resource's id (`[hydroshare_test_resource]
    authorized_sha256`), set by the developer at setup; unset is the unauthorized state. The id itself is never
    written to the repository, printed or compared by anything but its digest.
    """
    if expiry is None:
        with open(EXPIRY_FILE, "rb") as handle:
            expiry = tomllib.load(handle)
    row = expiry.get("hydroshare_test_resource")
    authorized = row.get("authorized_sha256") if isinstance(row, Mapping) else None
    if not isinstance(authorized, str) or not authorized.strip():
        return [
            Finding(
                "hydroshare-resource-unauthorized",
                "no dedicated private test resource is authorized; the developer records the SHA-256 of its id "
                "under [hydroshare_test_resource] at setup.",
            )
        ]
    resource = env.get(HYDROSHARE_RESOURCE_ENV, "").strip()
    if not resource:
        return []  # check_credentials_present names the absent variable
    if hashlib.sha256(resource.encode()).hexdigest() != authorized.strip().lower():
        return [
            Finding(
                "hydroshare-resource-not-authorized",
                f"{HYDROSHARE_RESOURCE_ENV} is not the resource the expiry file authorizes; the test clears "
                "every file of its resource, so it runs only against the authorized one.",
            )
        ]
    return []


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect, so an authenticated call reaches only the URL it was built for."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        return None


def urllib_transport(url: str, headers: Mapping[str, str]) -> int:
    """One read-only `GET` that follows no redirect; returns the HTTP status, including error statuses."""
    request = urllib.request.Request(url, headers=dict(headers), method="GET")
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=REQUEST_TIMEOUT_S) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code


def preflight_calls(env: Mapping[str, str], transport: Transport) -> list[Finding]:
    """Make one authenticated read-only call per service and name each service that does not answer 200."""
    base = env[ZENODO_BASE_ENV].strip().rstrip("/")
    basic = base64.b64encode(f"{env[HYDROSHARE_USER_ENV]}:{env[HYDROSHARE_PASSWORD_ENV]}".encode()).decode()
    calls = (
        ("zenodo", f"{base}/api/deposit/depositions?size=1", {"Authorization": f"Bearer {env[ZENODO_TOKEN_ENV]}"}),
        ("hydroshare", HYDROSHARE_USER_INFO, {"Authorization": f"Basic {basic}"}),
    )
    findings: list[Finding] = []
    for service, url, headers in calls:
        try:
            status = transport(url, headers)
        except Exception as exc:  # noqa: BLE001 - only the type name is reported, never the message or request
            findings.append(Finding("preflight-unreachable", f"{service}: {type(exc).__name__}"))
            continue
        if 300 <= status < 400:
            findings.append(
                Finding(
                    "preflight-redirect-refused", f"{service}: the pre-flight call answered a redirect (HTTP {status})"
                )
            )
        elif status != 200:
            findings.append(
                Finding("credential-rejected", f"{service}: the read-only pre-flight call answered HTTP {status}")
            )
    return findings


def run_check(
    env: Mapping[str, str], expiry: Mapping[str, object], today: dt.date, transport: Transport
) -> list[Finding]:
    """Every finding of the pre-flight. The network calls are made only when no earlier step found a failure."""
    findings = (
        refuse_production(env)
        + check_expiry(expiry, today)
        + check_credentials_present(env)
        + authorize_hydroshare_resource(env, expiry)
    )
    if not any(f.fatal for f in findings):
        findings += preflight_calls(env, transport)
    return findings


def _announce(finding: Finding) -> None:
    print(finding.render(), flush=True)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        level = "error" if finding.fatal else "warning"
        print(f"::{level} title={finding.code}::{finding.message}", flush=True)


def _check_main(args: argparse.Namespace) -> int:
    with open(args.expiry, "rb") as handle:
        expiry = tomllib.load(handle)
    today = dt.date.fromisoformat(args.today) if args.today else dt.datetime.now(dt.UTC).date()
    findings = run_check(os.environ, expiry, today, urllib_transport)
    for finding in findings:
        _announce(finding)
    fatal = [f for f in findings if f.fatal]
    print(f"credential pre-flight: {'FAILED' if fatal else 'passed'} ({len(fatal)} failure(s))", flush=True)
    return 1 if fatal else 0


def junit_counts(path: Path) -> dict[str, int] | None:
    """`tests`, `failures`, `errors` and `skipped` summed over the testsuites of a junit file, or None if unreadable."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return None
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    keys = ("tests", "failures", "errors", "skipped")
    return {key: sum(int(suite.get(key, 0)) for suite in suites) for key in keys}


def build_result(
    *, commit: str, ref: str, run_id: str, preflight: str, tests: str, counts: dict[str, int] | None
) -> dict[str, object]:
    """The result artifact. `verdict` is `passed` only for a clean run in which no test failed, errored or skipped."""
    clean = (
        preflight == "success"
        and tests == "success"
        and counts is not None
        and counts["tests"] > 0
        and counts["failures"] == 0
        and counts["errors"] == 0
        and counts["skipped"] == 0
    )
    return {
        "job": "credentialed",
        "commit": commit,
        "ref": ref,
        "run_id": run_id,
        "preflight": preflight,
        "tests": tests,
        "counts": counts,
        "verdict": "passed" if clean else "failed",
    }


def _head_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def _record_main(args: argparse.Namespace) -> int:
    counts = junit_counts(Path(args.junit))
    result = build_result(
        commit=args.commit or _head_commit(),
        ref=args.ref,
        run_id=os.environ.get("GITHUB_RUN_ID", ""),
        preflight=args.preflight,
        tests=args.tests,
        counts=counts,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"credentialed result: {result['verdict']} at {result['commit']}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="side-effect-free pre-flight; exit 1 on any failure")
    check.add_argument("--expiry", default=str(EXPIRY_FILE))
    check.add_argument("--today", help="YYYY-MM-DD; default is today in UTC")
    check.set_defaults(handler=_check_main)
    record = sub.add_parser("record", help="write the commit-bound result artifact")
    record.add_argument("--out", required=True)
    record.add_argument("--junit", required=True)
    record.add_argument("--ref", default="")
    record.add_argument("--commit", default="", help="default is `git rev-parse HEAD` of the checked-out tree")
    record.add_argument("--preflight", required=True, help="outcome of the pre-flight step")
    record.add_argument("--tests", required=True, help="outcome of the test step")
    record.set_defaults(handler=_record_main)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
