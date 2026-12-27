"""The release gate: one verdict for a candidate commit, computed from the evidence that exists for that commit.

A release is admitted only when every input names the candidate commit and reports a clean result:

* the check record, written by ``just check`` (``scripts/check.py``) at
  ``~/.local/state/hhemt/check/{commit}.json``: the commit, its tree, and exactly four steps (static, admission,
  fast, isolated), all passed, with non-zero test counts for fast and isolated;
* the union suite summary, ``summary.json`` from the private harness aggregator: ``scope=union``, GREEN,
  failed, unevaluated, absent and ``declared_not_attempted`` all empty, every incidental skip listed with a
  reason in ``tests/release_allowed_skips.toml``, and covered plus incidental skips equal to collected;
* the GPU record, written by ``tests/_result_record.py`` for the ``gpu-a100-80`` job: verdict PASS, the
  candidate commit as its subject, and both GPU tests ``passed``.

``tests/release_allowed_skips.toml`` may never name a live-deposit test, and the only solver tests (the
``kind = "solver"`` rows of ``tests/simulation_census.toml``) it may name are the two GPU tests.

``--pack FILE`` distills the three state files into one small evidence file, passed as the single input of the
manual ``Release gate`` workflow; the workflow decodes it and evaluates it with ``--evidence FILE``. Without
``--evidence`` the gate reads the three files from the state directory for the resolved candidate commit.

Exit status: 0 admitted, 1 refused, 2 the gate could not read its evidence (a malformed or missing state file,
an unresolvable commit or tree, an unreadable allowed-skip list or simulation census).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

EXIT_ADMITTED = 0
EXIT_REFUSED = 1
EXIT_UNREADABLE = 2

REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_ROOT = Path.home() / ".local" / "state" / "hhemt"
CHECK_DIR = "check"
RELEASE_EVIDENCE_DIR = "release-evidence"
UNION_SUMMARY_FILE = "summary.json"
GPU_RECORD_FILE = "gpu_record.json"
ALLOWED_SKIPS = REPO_ROOT / "tests" / "release_allowed_skips.toml"
SIMULATION_CENSUS = REPO_ROOT / "tests" / "simulation_census.toml"

CHECK_STEPS = ("static", "admission", "fast", "isolated")
POSITIVE_STEPS = ("fast", "isolated")
PASSED = "passed"
UNION_SCOPE = "union"
GREEN = "GREEN"
GPU_VERDICT = "PASS"
PACK_SCHEMA = 1

#: The two GPU tests, in the form the result record's ``outcomes`` uses; their passes are the GPU record, and they
#: are the only solver tests ``tests/release_allowed_skips.toml`` may name (the CPU suite skips them for want of an
#: A100).
GPU_TESTS = (
    "tests/test_native_gpu_link_rivanna.py::test_the_rendered_a100_script_builds_triton_exe",
    "tests/test_native_gpu_link_rivanna.py::"
    "test_the_launchers_ld_library_path_resolves_mpi_to_the_modules_and_libstdcpp_to_conda",
)

#: The live-deposit roundtrip modules: they write to the Zenodo sandbox or HydroShare and may never be excused by
#: the allowed-skip list.
LIVE_DEPOSIT_TEST_FILES = (
    "tests/test_zenodo_roundtrip_light_e2e.py",
    "tests/test_hydroshare_roundtrip_light_e2e.py",
    "tests/test_doi_roundtrip_e2e.py",
)

SOLVER_KIND = "solver"

_CHECK_RECORD_KEYS = ("commit", "tree", "workers", "steps")
_UNION_KEYS = ("source_sha", "scope", "verdict", "declared_not_attempted", "incidental_skips")
_UNION_COUNT_KEYS = ("collected", "covered", "failed", "unevaluated", "absent", "incidental_skips")
_GPU_KEYS = ("verdict", "subject", "outcomes", "harness_findings")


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


def read_node_list(value: object, what: str) -> list[str] | None:
    """A list of test node ids; None when absent; UnreadableEvidence when present and not a list."""
    if value is None:
        return None
    if not isinstance(value, list):
        raise UnreadableEvidence(f"{what} is {type(value).__name__}, not a list")
    return [node if isinstance(node, str) else str(node) for node in value]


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


def load_allowed_skips(path: Path = ALLOWED_SKIPS) -> Mapping[str, str]:
    """The ``[skips]`` table of the allowed-incidental-skip file: node id -> reason."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UnreadableEvidence(f"{path} is not a readable allowed-skip list: {exc}") from None
    skips = data.get("skips")
    if not isinstance(skips, Mapping):
        raise UnreadableEvidence(f"{path} has no [skips] table")
    return skips


def solver_node_ids(path: Path = SIMULATION_CENSUS) -> frozenset[str]:
    """The node ids the simulation census declares ``kind = "solver"``."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        return frozenset(
            str(row["id"])
            for row in data.get("node", [])
            if isinstance(row, Mapping) and row.get("kind") == SOLVER_KIND
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise UnreadableEvidence(f"{path} is not a readable simulation census: {exc}") from None


def judge_allowed_skips(report: Report, allowed: Mapping[str, object], solver_ids: frozenset[str]) -> None:
    """Refuse an allowed-skip entry with no reason, a live-deposit test, or a solver test that is not a GPU test."""
    for node, reason in allowed.items():
        if not isinstance(reason, str) or not reason.strip():
            report.refusals.append(f"allowed skips: {node} has no reason")
        if node.split("::", 1)[0] in LIVE_DEPOSIT_TEST_FILES:
            report.refusals.append(f"allowed skips: live-deposit test {node} may never be listed")
        elif node in solver_ids and node not in GPU_TESTS:
            report.refusals.append(f"allowed skips: solver test {node} is not one of the two GPU tests")


def judge_check_record(report: Report, record: Mapping, candidate: str, tree: str) -> None:
    """Refuse a check record of another commit or tree, a missing or extra step, a not-passed step, or a zero count."""
    if record.get("commit") != candidate:
        report.refusals.append(f"check record: commit {record.get('commit')}, not the candidate")
    if record.get("tree") != tree:
        report.refusals.append(f"check record: tree {record.get('tree')}, not the candidate's tree {tree}")
    steps = record.get("steps")
    if not isinstance(steps, Mapping):
        raise UnreadableEvidence(f"check record: steps is {type(steps).__name__}, not an object")
    missing = [name for name in CHECK_STEPS if name not in steps]
    extra = sorted(set(steps) - set(CHECK_STEPS))
    if missing:
        report.refusals.append(f"check record: missing step(s) {', '.join(missing)}")
    if extra:
        report.refusals.append(f"check record: unexpected step(s) {', '.join(extra)}")
    report.counts["check_steps"] = len(steps)
    for name in CHECK_STEPS:
        step = steps.get(name)
        if step is None:
            continue
        if not isinstance(step, Mapping):
            raise UnreadableEvidence(f"check record: step {name!r} is {type(step).__name__}, not an object")
        status = step.get("status")
        if status != PASSED:
            report.refusals.append(f"check record: step {name!r} is {status!r}, not {PASSED!r}")
        tests = read_count(step, "tests", f"check record step {name!r}")
        report.counts[f"check_{name}_tests"] = tests
        if name in POSITIVE_STEPS and tests <= 0:
            report.refusals.append(f"check record: step {name!r} counts no tests")


def judge_union_summary(report: Report, summary: Mapping, candidate: str, allowed: Mapping[str, object]) -> None:
    """Refuse a union summary of the wrong commit, scope or verdict, with unclean counts or unlisted skips."""
    counts = summary.get("counts")
    if counts is None:
        counts = {}
    if not isinstance(counts, Mapping):
        raise UnreadableEvidence(f"union summary: counts is {type(counts).__name__}, not an object")
    for key in _UNION_COUNT_KEYS:
        report.counts[f"union_{key}"] = read_count(counts, key, "union summary")
    if summary.get("source_sha") != candidate:
        report.refusals.append(f"union summary: source_sha {summary.get('source_sha')}, not the candidate")
    if summary.get("scope") != UNION_SCOPE:
        report.refusals.append(f"union summary: scope {summary.get('scope')!r}, not {UNION_SCOPE!r}")
    if summary.get("verdict") != GREEN:
        report.refusals.append(f"union summary: verdict {summary.get('verdict')!r}, not {GREEN!r}")
    for key in ("failed", "unevaluated", "absent"):
        if report.counts[f"union_{key}"]:
            report.refusals.append(f"union summary: {report.counts[f'union_{key}']} test(s) {key}")
    if report.counts["union_covered"] <= 0:
        report.refusals.append("union summary: no test is covered")
    not_attempted = read_node_list(summary.get("declared_not_attempted"), "union summary: declared_not_attempted")
    if not_attempted is None:
        report.refusals.append("union summary: no declared_not_attempted list")
    elif not_attempted:
        report.refusals.append(f"union summary: {len(not_attempted)} test(s) declared but not attempted")
    incidental = read_node_list(summary.get("incidental_skips"), "union summary: incidental_skips")
    if incidental is None:
        report.refusals.append("union summary: no incidental_skips list")
        incidental = []
    duplicates = len(incidental) - len(set(incidental))
    if duplicates:
        report.refusals.append(f"union summary: {duplicates} duplicate incidental skip id(s)")
    if report.counts["union_incidental_skips"] != len(incidental):
        report.refusals.append(
            f"union summary: counts.incidental_skips={report.counts['union_incidental_skips']} "
            f"but the list holds {len(incidental)}"
        )
    covered = report.counts["union_covered"]
    collected = report.counts["union_collected"]
    if covered + len(incidental) != collected:
        report.refusals.append(
            f"union summary: covered {covered} plus incidental skips {len(incidental)} is not collected {collected}"
        )
    allowed_incidental = 0
    for node in incidental:
        if node not in allowed:
            report.refusals.append(f"union summary: incidental skip {node} is not listed in {ALLOWED_SKIPS.name}")
            continue
        reason = allowed[node]
        if not isinstance(reason, str) or not reason.strip():
            report.refusals.append(f"union summary: incidental skip {node} has no reason in {ALLOWED_SKIPS.name}")
        else:
            allowed_incidental += 1
    report.counts["union_incidental_allowed"] = allowed_incidental


def judge_gpu_record(report: Report, record: Mapping, candidate: str) -> None:
    """Refuse a GPU record that is not PASS at the candidate commit with both GPU tests passed."""
    if record.get("verdict") != GPU_VERDICT:
        report.refusals.append(f"gpu record: verdict {record.get('verdict')!r}, not {GPU_VERDICT!r}")
    subject = record.get("subject")
    if not isinstance(subject, Mapping):
        raise UnreadableEvidence(f"gpu record: subject is {type(subject).__name__}, not an object")
    if subject.get("head_sha") != candidate:
        report.refusals.append(f"gpu record: subject is {subject.get('head_sha')}, not the candidate")
    if subject.get("matches") is not True:
        report.refusals.append(f"gpu record: subject matches is {subject.get('matches')!r}, not True")
    if "requested_sha" in subject and subject.get("requested_sha") != candidate:
        report.refusals.append(f"gpu record: requested subject is {subject.get('requested_sha')}, not the candidate")
    outcomes = record.get("outcomes")
    if not isinstance(outcomes, Mapping):
        raise UnreadableEvidence(f"gpu record: outcomes is {type(outcomes).__name__}, not an object")
    passed = 0
    for node in GPU_TESTS:
        outcome = outcomes.get(node)
        if outcome != PASSED:
            report.refusals.append(f"gpu record: {node} is {outcome!r}, not {PASSED!r}")
        else:
            passed += 1
    report.counts["gpu_tests_passed"] = passed
    findings = record.get("harness_findings") or []
    if findings:
        report.refusals.append(f"gpu record: {len(findings)} harness finding(s)")


def evaluate(
    candidate: str,
    tree: str,
    *,
    check_record: Mapping,
    union_summary: Mapping,
    gpu_record: Mapping,
    allowed_skips: Mapping[str, object] | None = None,
    solver_ids: frozenset[str] | None = None,
) -> Report:
    """The verdict over already-read evidence; the allowed-skip list and census are read from the tree unless given."""
    report = Report(candidate=candidate)
    allowed = load_allowed_skips() if allowed_skips is None else allowed_skips
    solvers = solver_node_ids() if solver_ids is None else solver_ids
    judge_allowed_skips(report, allowed, solvers)
    judge_check_record(report, check_record, candidate, tree)
    judge_union_summary(report, union_summary, candidate, allowed)
    judge_gpu_record(report, gpu_record, candidate)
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


def pack(check_record: Mapping, union_summary: Mapping, gpu_record: Mapping) -> Mapping:
    """Distill the three evidence objects into the small packed evidence file, keeping every field the gate reads."""
    check: dict[str, object] = {key: check_record[key] for key in _CHECK_RECORD_KEYS if key in check_record}
    steps = check_record.get("steps")
    if isinstance(steps, Mapping):
        check["steps"] = {
            name: {key: step[key] for key in ("status", "tests") if key in step} if isinstance(step, Mapping) else step
            for name, step in steps.items()
        }
    union: dict[str, object] = {key: union_summary[key] for key in _UNION_KEYS if key in union_summary}
    counts = union_summary.get("counts")
    if isinstance(counts, Mapping):
        union["counts"] = {key: counts[key] for key in _UNION_COUNT_KEYS if key in counts}
    gpu: dict[str, object] = {key: gpu_record[key] for key in _GPU_KEYS if key in gpu_record}
    return {"schema": PACK_SCHEMA, "check_record": check, "union_summary": union, "gpu_record": gpu}


def read_packed_evidence(path: Path) -> tuple[Mapping, Mapping, Mapping]:
    """The three evidence objects of a packed evidence file."""
    data = read_json(path)
    if data.get("schema") != PACK_SCHEMA:
        raise UnreadableEvidence(f"{path} carries schema {data.get('schema')!r}, not {PACK_SCHEMA}")
    parts: list[Mapping] = []
    for key in ("check_record", "union_summary", "gpu_record"):
        part = data.get(key)
        if not isinstance(part, Mapping):
            raise UnreadableEvidence(f"{path}: {key} is {type(part).__name__}, not an object")
        parts.append(part)
    check, union, gpu = parts
    return check, union, gpu


def local_paths(commit: str, state_root: Path) -> tuple[Path, Path, Path]:
    """The check record and the two release-evidence files of ``commit`` under ``state_root``."""
    evidence = state_root / RELEASE_EVIDENCE_DIR / commit
    return (
        state_root / CHECK_DIR / f"{commit}.json",
        evidence / UNION_SUMMARY_FILE,
        evidence / GPU_RECORD_FILE,
    )


def resolve_commit(ref: str) -> str:
    """The full commit sha of ``ref`` in the current repository."""
    try:
        return subprocess.check_output(["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise UnreadableEvidence(f"cannot resolve {ref!r} to a commit: {exc}") from None


def resolve_tree(commit: str) -> str:
    """The full tree sha of ``commit`` in the current repository."""
    try:
        return subprocess.check_output(["git", "rev-parse", "--verify", f"{commit}^{{tree}}"], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise UnreadableEvidence(f"cannot resolve the tree of {commit!r}: {exc}") from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="release_gate", description=(__doc__ or "").partition("\n\n")[0])
    parser.add_argument("--candidate", default="HEAD", help="the commit to release (resolved to a full sha)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--pack", type=Path, metavar="FILE", help="pack the local state files for the candidate into FILE and exit"
    )
    mode.add_argument(
        "--evidence", type=Path, metavar="FILE", help="the packed evidence file to evaluate (the workflow input)"
    )
    parser.add_argument(
        "--state-root",
        type=Path,
        default=STATE_ROOT,
        help="root of the local check record and release evidence (default: ~/.local/state/hhemt)",
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    resolve: Callable[[str], str] = resolve_commit,
    tree_of: Callable[[str], str] = resolve_tree,
) -> int:
    args = build_parser().parse_args(argv)
    try:
        candidate = resolve(args.candidate)
        if args.pack is not None:
            check_path, union_path, gpu_path = local_paths(candidate, args.state_root)
            packed = pack(read_json(check_path), read_json(union_path), read_json(gpu_path))
            try:
                args.pack.parent.mkdir(parents=True, exist_ok=True)
                args.pack.write_text(json.dumps(packed, indent=2) + "\n", encoding="utf-8")
            except OSError as exc:
                raise UnreadableEvidence(f"cannot write {args.pack}: {exc}") from None
            print(f"packed release evidence for {candidate} into {args.pack}")
            return EXIT_ADMITTED
        tree = tree_of(candidate)
        if args.evidence is not None:
            check, union, gpu = read_packed_evidence(args.evidence)
        else:
            check_path, union_path, gpu_path = local_paths(candidate, args.state_root)
            check, union, gpu = read_json(check_path), read_json(union_path), read_json(gpu_path)
        report = evaluate(candidate, tree, check_record=check, union_summary=union, gpu_record=gpu)
    except UnreadableEvidence as exc:
        print(f"release gate could not read its evidence: {exc}", file=sys.stderr)
        return EXIT_UNREADABLE
    print(report.render())
    return EXIT_ADMITTED if report.admitted else EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
