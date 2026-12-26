"""The release gate: one verdict for a candidate commit, computed from the evidence that exists for that commit.

A release is admitted only when every input below describes the candidate commit and reports a clean result:

* D, the hosted test jobs of ``test.yml`` (``shard ...``, ``isolated nodes ...``, ``admission``), read as check runs
  through the GitHub API;
* H, the compile-bearing job of ``compile-tests.yml`` (``compile-synth-render-gate``), read the same way;
* the credentialed job's ``result.json`` artifact (``scripts/ci/credential_preflight.py record``), which names the
  commit it ran;
* the cluster list's ``summary.selection.json``, written by the scheduled cluster-list run over the cluster list's ids;
* the union ``summary.json``, written by the private harness aggregator.

A missing, skipped, failed, cancelled or other-commit input refuses the release, and the verdict prints the counts that
were read, so a reader sees what was checked and not only that something failed. The gate reads no workflow file: the
names above are the one place that says which check runs stand for D and H.

Exit status: 0 admitted, 1 refused, 2 the gate could not read its evidence (a malformed file, no token, an API error).
That last case is a refusal as well; it is a separate code so a broken gate is not mistaken for a failing candidate.
"""

from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
import os
import subprocess
import sys
import tomllib
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

EXIT_ADMITTED = 0
EXIT_REFUSED = 1
EXIT_UNREADABLE = 2

#: Check-run names that stand for D (test.yml) and H (compile-tests.yml). Each entry is a prefix: ``shard `` matches
#: every ``shard N of M`` job, and at least one run must match each entry.
D_CHECKS = ("shard ", "isolated nodes", "admission")
H_CHECKS = ("compile-synth-render-gate",)

CLUSTER_LIST = Path(__file__).resolve().parents[1] / "tests" / "cluster_only_nodes.toml"
TAIL_POLICY = Path(__file__).resolve().parents[1] / "src" / "hhemt" / "suite" / "policy.py"
SELECTION_SCOPE = "selection"
UNION_SCOPE = "union"
GREEN = "GREEN"
CREDENTIALED_PASSED = "passed"
_API = "https://api.github.com"
_PER_PAGE = 100
_TIMEOUT_SECONDS = 30


class UnreadableEvidence(Exception):
    """Raised when an input cannot be read at all, as opposed to read and found wanting."""


def read_count(counts: object, key: str, source: str) -> int:
    """``counts[key]`` as an int (0 when absent); UnreadableEvidence when ``counts`` is not an object of ints."""
    if counts is None:
        return 0
    if not isinstance(counts, Mapping):
        raise UnreadableEvidence(f"{source}: counts is {type(counts).__name__}, not an object")
    value = counts.get(key, 0)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        raise UnreadableEvidence(f"{source}: counts[{key!r}] is {value!r}, not an integer")
    return value


@dataclass
class Report:
    """What the gate read and what it refused."""

    candidate: str
    refusals: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def admitted(self) -> bool:
        return not self.refusals

    def render(self) -> str:
        lines = [f"release gate for {self.candidate}"]
        lines += [f"  read {name}={value}" for name, value in self.counts.items()]
        lines += [f"  REFUSED: {refusal}" for refusal in self.refusals]
        lines.append("ADMITTED" if self.admitted else f"REFUSED ({len(self.refusals)} finding(s))")
        return "\n".join(lines)


def check_runs(report: Report, runs: list[Mapping], prefixes: tuple[str, ...], label: str) -> None:
    """Refuse a ``label`` check that has no run, or a run that is not a completed success at the candidate commit."""
    read = ok = 0
    for prefix in prefixes:
        found = [run for run in runs if str(run.get("name", "")).startswith(prefix)]
        if not found:
            report.refusals.append(f"{label}: no check run named {prefix.strip()!r} for this commit")
            continue
        for run in found:
            read += 1
            name = run.get("name")
            if run.get("head_sha") != report.candidate:
                report.refusals.append(f"{label}: {name!r} ran at {run.get('head_sha')}, not the candidate")
            elif run.get("status") != "completed":
                report.refusals.append(f"{label}: {name!r} is {run.get('status')}, not completed")
            elif run.get("conclusion") != "success":
                # `skipped` lands here on purpose: a skipped required job is no evidence.
                report.refusals.append(f"{label}: {name!r} concluded {run.get('conclusion')!r}, not 'success'")
            else:
                ok += 1
    report.counts[f"{label}_check_runs"] = read
    report.counts[f"{label}_check_runs_success"] = ok


def credentialed(report: Report, result: Mapping) -> None:
    """Refuse a credentialed result that is not a passed run at the candidate commit."""
    counts = result.get("counts") or {}
    report.counts["credentialed_tests"] = read_count(counts, "tests", "credentialed result")
    if result.get("commit") != report.candidate:
        report.refusals.append(f"credentialed: result is for commit {result.get('commit')}, not the candidate")
    if result.get("verdict") != CREDENTIALED_PASSED:
        report.refusals.append(f"credentialed: verdict {result.get('verdict')!r}, not {CREDENTIALED_PASSED!r}")
    if report.counts["credentialed_tests"] <= 0:
        report.refusals.append("credentialed: the result counts no tests")


def cluster_list_ids(path: Path = CLUSTER_LIST) -> frozenset[str]:
    """The node ids of the cluster list."""
    try:
        return frozenset(node["id"] for node in tomllib.loads(path.read_text(encoding="utf-8"))["node"])
    except (OSError, ValueError, KeyError) as exc:
        raise UnreadableEvidence(f"{path} is not a readable cluster list: {exc}") from None


def cluster_list_files(path: Path = CLUSTER_LIST) -> frozenset[str]:
    """The test files that hold the cluster list's nodes: the aggregator's ``select_files`` names files, not ids."""
    return frozenset(node_id.split("::", 1)[0] for node_id in cluster_list_ids(path))


def tail_files(policy: Path = TAIL_POLICY) -> frozenset[str]:
    """The test files holding the suite tail's node ids, which the planner requires in every file-list selection."""
    spec = importlib.util.spec_from_file_location("_release_gate_suite_policy", policy)
    try:
        if spec is None or spec.loader is None:
            raise ImportError(f"no import spec for {policy}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return frozenset(node.split("::", 1)[0] for node in module.TAIL_NODE_IDS)
    except (OSError, AttributeError, ImportError) as exc:
        raise UnreadableEvidence(f"{policy} does not yield the tail node ids: {exc}") from None


def suite_summary(
    report: Report,
    summary: Mapping,
    label: str,
    scope: str,
    list_files: tuple[frozenset[str], frozenset[str]] | None = None,
) -> None:
    """Refuse a suite summary of the wrong scope or commit, a not-GREEN verdict, or any unclean count.

    ``list_files`` is (required, allowed): the summary must carry ``select_files`` (the sorted test-file paths the
    aggregator records), name every required file and name nothing outside the allowed ones, so a selection over some
    other list cannot stand for the cluster list and a summary that names no list is refused.
    """
    counts = summary.get("counts") or {}
    for key in ("collected", "covered", "failed", "unevaluated", "absent"):
        report.counts[f"{label}_{key}"] = read_count(counts, key, label)
    if summary.get("scope") != scope:
        report.refusals.append(f"{label}: scope {summary.get('scope')!r}, not {scope!r}")
    if summary.get("source_sha") != report.candidate:
        report.refusals.append(f"{label}: source_sha {summary.get('source_sha')}, not the candidate")
    if summary.get("verdict") != GREEN:
        report.refusals.append(f"{label}: verdict {summary.get('verdict')!r}, not {GREEN!r}")
    for key in ("failed", "unevaluated", "absent"):
        if report.counts[f"{label}_{key}"]:
            report.refusals.append(f"{label}: {report.counts[f'{label}_{key}']} test(s) {key}")
    if report.counts[f"{label}_covered"] <= 0:
        report.refusals.append(f"{label}: no test is covered")
    if list_files is not None:
        named = summary.get("select_files")
        if not isinstance(named, list):
            report.refusals.append(f"{label}: no select_files list, so it cannot be tied to the cluster list")
        else:
            required, allowed = list_files
            missing, extra = required - set(map(str, named)), set(map(str, named)) - allowed
            if missing or extra:
                report.refusals.append(
                    f"{label}: select_files misses {len(missing)} cluster-list file(s), names {len(extra)} outside it"
                )


def evaluate(
    candidate: str,
    *,
    check_run_list: list[Mapping],
    credentialed_result: Mapping,
    selection_summary: Mapping,
    union_summary: Mapping,
    cluster_files: frozenset[str] | None = None,
) -> Report:
    """The verdict over already-read evidence; the cluster list's files are read from the tree unless given."""
    report = Report(candidate=candidate)
    check_runs(report, check_run_list, D_CHECKS, "D")
    check_runs(report, check_run_list, H_CHECKS, "H")
    credentialed(report, credentialed_result)
    required = cluster_list_files() if cluster_files is None else cluster_files
    allowed = required | tail_files()
    suite_summary(report, selection_summary, "cluster_list", SELECTION_SCOPE, (required, allowed))
    suite_summary(report, union_summary, "union", UNION_SCOPE)
    return report


def read_json(path: Path) -> Mapping:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise UnreadableEvidence(f"{path} does not exist") from None
    except (OSError, ValueError) as exc:
        raise UnreadableEvidence(f"{path} is unreadable: {exc}") from None
    if not isinstance(data, dict):
        raise UnreadableEvidence(f"{path} holds {type(data).__name__}, not an object")
    return data


def fetch_check_runs(repo: str, sha: str, token: str) -> list[Mapping]:
    """Every check run of ``sha`` through the GitHub API, following pagination."""
    runs: list[Mapping] = []
    page = 1
    while True:
        url = f"{_API}/repos/{repo}/commits/{sha}/check-runs?per_page={_PER_PAGE}&page={page}"
        request = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
                body = json.load(response)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise UnreadableEvidence(f"GitHub API read of {url} failed: {exc}") from None
        batch = body.get("check_runs")
        if not isinstance(batch, list):
            raise UnreadableEvidence(f"GitHub API read of {url} carried no check_runs list")
        runs.extend(batch)
        if len(runs) >= read_count(body, "total_count", "GitHub API response") or not batch:
            return runs
        page += 1


def resolve_commit(ref: str) -> str:
    """The full commit sha of ``ref`` in the current repository."""
    try:
        return subprocess.check_output(["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise UnreadableEvidence(f"cannot resolve {ref!r} to a commit: {exc}") from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="release_gate", description=(__doc__ or "").partition("\n\n")[0])
    parser.add_argument("--candidate", default="HEAD", help="the commit to release (resolved to a full sha)")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"), help="owner/name for the API reads")
    parser.add_argument("--credentialed-result", type=Path, required=True, help="the credentialed job's result.json")
    parser.add_argument("--selection-summary", type=Path, required=True, help="the cluster-list summary.selection.json")
    parser.add_argument("--union-summary", type=Path, required=True, help="the union summary.json")
    return parser


def main(
    argv: list[str] | None = None,
    *,
    fetch: Callable[[str, str, str], list[Mapping]] = fetch_check_runs,
    resolve: Callable[[str], str] = resolve_commit,
    environ: Mapping[str, str] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    env = os.environ if environ is None else environ
    try:
        if not args.repo:
            raise UnreadableEvidence("no repository: pass --repo or set GITHUB_REPOSITORY")
        token = env.get("GITHUB_TOKEN") or env.get("GH_TOKEN")
        if not token:
            raise UnreadableEvidence("no GITHUB_TOKEN or GH_TOKEN for the check-run read")
        candidate = resolve(args.candidate)
        report = evaluate(
            candidate,
            check_run_list=fetch(args.repo, candidate, token),
            credentialed_result=read_json(args.credentialed_result),
            selection_summary=read_json(args.selection_summary),
            union_summary=read_json(args.union_summary),
        )
    except UnreadableEvidence as exc:
        print(f"release gate could not read its evidence: {exc}", file=sys.stderr)
        return EXIT_UNREADABLE
    print(report.render())
    return EXIT_ADMITTED if report.admitted else EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
