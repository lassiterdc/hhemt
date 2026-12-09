"""AC-C5-1: the whole-suite command F, its disk check and its record, with no solver and no real collection.

Every test drives ``scripts/full_suite.py::main`` with an injected collector, partition and pytest runner, so the
command runs end to end (disk check, plan, session environment, record step) over a handful of synthetic node ids. No
child pytest is started, no solver is built and the real partition is not read.

The unproven controls are the four nodes of the DR-17 ruled row: an unproven ``compile_tier`` node and an unproven
node outside ``compile_tier`` (the second is also selected by H alone), each exercised in both disk arms.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt._compile_venue import COMPILE_VENUE_ENV

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "full_suite.py"
_spec = importlib.util.spec_from_file_location("full_suite_under_test", _SCRIPT)
fs = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fs
_spec.loader.exec_module(fs)

REMAINDER_ONLY = "tests/t.py::remainder_only"  # compile_tier, selected by solver-remainder only
HOSTED_COMPILE = "tests/t.py::hosted_compile"  # compile_tier, selected by H
CLUSTER_ONLY = "tests/t.py::cluster_only"  # in C, compile_tier
CREDENTIALED = "tests/t.py::credentialed"  # credential-gated, no solver
UNPROVEN_COMPILE = "tests/t.py::unproven_compile"  # unproven, compile_tier, selected by solver-remainder
UNPROVEN_PLAIN = "tests/t.py::unproven_plain"  # unproven, outside compile_tier
UNPROVEN_H_ONLY = "tests/t.py::unproven_h_only"  # unproven, outside compile_tier, selected by H alone
PLAIN = "tests/t.py::plain"  # ordinary fast test
ORPHAN = "tests/t.py::orphan"  # compile_tier, selected by neither hosted job: an invalid partition

COLLECTED = [
    REMAINDER_ONLY,
    HOSTED_COMPILE,
    CLUSTER_ONLY,
    CREDENTIALED,
    UNPROVEN_COMPILE,
    UNPROVEN_PLAIN,
    UNPROVEN_H_ONLY,
    PLAIN,
]
COMPILE_TIER = {REMAINDER_ONLY, HOSTED_COMPILE, CLUSTER_ONLY, UNPROVEN_COMPILE, ORPHAN}


def _partition(**overrides):
    base = {
        "catalogue": {CLUSTER_ONLY},
        "unproven": {UNPROVEN_COMPILE, UNPROVEN_PLAIN, UNPROVEN_H_ONLY},
        "hosted": {HOSTED_COMPILE, UNPROVEN_H_ONLY},
        "remainder": {REMAINDER_ONLY, UNPROVEN_COMPILE},
        "credentialed": {CREDENTIALED},
    }
    base.update(overrides)
    return fs.Partition(**{key: frozenset(value) for key, value in base.items()})


def _collector(collected, compile_tier):
    def collect(args):
        return list(compile_tier if "compile_tier" in args else collected)

    return collect


def _command(
    tmp_path, free_bytes, *, collected=COLLECTED, part=None, checkouts=1, base_env=None, outcomes=None, select=None
):
    """Run the command once. Returns (exit status, record, the environment the child pytest session received)."""
    seen = {}
    outcome_for = outcomes or {}

    def run_pytest(argv, env):
        seen["argv"], seen["env"] = list(argv), dict(env)
        not_run = set(json.loads(Path(env[fs.PLAN_ENV]).read_text())["not_run"])
        ran = {n: outcome_for.get(n, "passed") for n in collected if n not in not_run}
        selected = list(ran) if select is None else select(list(ran))
        Path(env[fs.OUTCOMES_ENV]).write_text(json.dumps({"selected": selected, "outcomes": ran}))
        return 0

    status = fs.main(
        ["--free-bytes", str(free_bytes), "--record", str(tmp_path / "record.json")],
        collect=_collector(collected, COMPILE_TIER & set(collected)),
        run_pytest=run_pytest,
        load=lambda _root, _collect: part or _partition(),
        checkouts=lambda _root: [Path(f"/checkout/{i}") for i in range(checkouts)],
        base_env=base_env if base_env is not None else {},
    )
    return status, json.loads((tmp_path / "record.json").read_text()), seen["env"]


def _footprint(checkouts):
    return fs.SHARED_FOOTPRINT + fs.CHECKOUT_FOOTPRINT * checkouts


# ---- the disk check ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("checkouts", [0, 1, 4])
def test_the_check_passes_at_exactly_the_footprint_and_fails_one_byte_below(checkouts):
    assert fs.DiskCheck(free_bytes=_footprint(checkouts), checkouts_counted=checkouts).passes
    assert not fs.DiskCheck(free_bytes=_footprint(checkouts) - 1, checkouts_counted=checkouts).passes


def test_the_record_carries_the_reading_the_count_both_footprints_and_the_result_under_each(tmp_path):
    free = fs.SHARED_FOOTPRINT + fs.CHECKOUT_FOOTPRINT  # covers the shared footprint and one checkout, not three
    _status, record, _env = _command(tmp_path, free, checkouts=3)
    disk = record["disk"]
    assert disk["free_bytes"] == free
    assert disk["checkouts_counted"] == 3
    assert disk["footprints"] == {"shared_bytes": fs.SHARED_FOOTPRINT, "per_checkout_bytes": fs.CHECKOUT_FOOTPRINT}
    assert disk["result"] == {"shared": True, "shared_plus_checkouts": False}
    assert disk["passed"] is False


def _build(software, rel, markers, exe, size=1):
    build = software / rel
    build.mkdir(parents=True, exist_ok=True)
    (build / "compilation.log").write_text("\n".join(markers))
    if exe:
        (build / exe).write_bytes(b"x" * size)


def _complete_tier(software):
    _build(
        software, "triton/build_tritonswmm_cpu", ["Built target swmm5", "[100%] Built target triton.exe"], "triton.exe"
    )
    _build(software, "triton/build_triton_cpu", ["[100%] Built target triton.exe"], "triton.exe")
    _build(software, "swmm", ["Built target runswmm"], "runswmm")


@pytest.fixture
def checkout_software(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    return checkout, fs.cache_paths.software_root(fs.cache_paths.tier_address_for(checkout))


def test_a_checkout_with_the_complete_solver_tier_is_not_counted(tmp_path, monkeypatch, checkout_software):
    built, software = checkout_software
    unbuilt = tmp_path / "unbuilt"
    unbuilt.mkdir()
    _complete_tier(software)
    monkeypatch.setattr(fs, "machine_checkouts", lambda _root: [built, unbuilt])
    assert fs.has_compiled_solver(built)
    assert fs.counted_checkouts(tmp_path) == [unbuilt]


@pytest.mark.parametrize(
    "spoil",
    [
        "zero-byte-triton",
        "log-without-marker",
        "missing-triton-only-build",
        "missing-swmm-build",
        "executable-only",
        "unrelated-gpu-build",
    ],
)
def test_a_partial_zero_byte_or_unrelated_build_still_counts_the_checkout(checkout_software, spoil):
    checkout, software = checkout_software
    if spoil == "unrelated-gpu-build":
        _build(
            software,
            "triton/build_tritonswmm_gpu",
            ["Built target swmm5", "[100%] Built target triton.exe"],
            "triton.exe",
        )
    elif spoil == "executable-only":
        (software / "triton" / "build_tritonswmm_cpu").mkdir(parents=True)
        (software / "triton" / "build_tritonswmm_cpu" / "triton.exe").write_bytes(b"x")
    else:
        _complete_tier(software)
        if spoil == "zero-byte-triton":
            (software / "triton/build_triton_cpu/triton.exe").write_bytes(b"")
        elif spoil == "log-without-marker":
            (software / "triton/build_tritonswmm_cpu/compilation.log").write_text("Built target swmm5")
        elif spoil == "missing-triton-only-build":
            (software / "triton/build_triton_cpu/compilation.log").unlink()
        elif spoil == "missing-swmm-build":
            (software / "swmm/compilation.log").unlink()
    assert not fs.has_compiled_solver(checkout)


# ---- the low-disk arm ---------------------------------------------------------------------------------------------


def test_low_disk_deselects_every_compile_tier_item_and_records_its_hosted_selection(tmp_path):
    status, record, env = _command(tmp_path, 0)
    tests = record["tests"]
    assert status == 0
    assert COMPILE_COUNT_NOT_RUN <= {n for n, row in tests.items() if row["disposition"] == "deselected"}
    for node, selectors in ((REMAINDER_ONLY, ["solver-remainder"]), (HOSTED_COMPILE, ["H"])):
        assert tests[node] == {"disposition": "deselected", "selected_by": selectors, "outcome": "not evaluated"}
    assert COMPILE_VENUE_ENV not in env


COMPILE_COUNT_NOT_RUN = {REMAINDER_ONLY, HOSTED_COMPILE, UNPROVEN_COMPILE}


def test_low_disk_withholds_a_venue_the_invoking_shell_already_exported(tmp_path):
    _status, _record, env = _command(tmp_path, 0, base_env={COMPILE_VENUE_ENV: "toolchain"})
    assert COMPILE_VENUE_ENV not in env


def test_low_disk_keeps_the_tests_outside_compile_tier_running(tmp_path):
    _status, record, _env = _command(tmp_path, 0)
    for node in (PLAIN, UNPROVEN_PLAIN, UNPROVEN_H_ONLY):
        assert record["tests"][node]["disposition"] == "run"
        assert record["tests"][node]["outcome"] == "passed"


def test_an_invalid_partition_that_leaves_a_compile_tier_node_unselected_fails_the_record_step(tmp_path):
    part = _partition()  # ORPHAN is compile_tier, outside C, outside the credentialed set, in neither H nor R
    status, record, _env = _command(tmp_path, 0, collected=[*COLLECTED, ORPHAN], part=part)
    assert status == fs.EXIT_MISSING_COVER
    assert record["tests"][ORPHAN]["missing_hosted_cover"] is True
    assert record["tests"][ORPHAN]["outcome"] == "not evaluated"
    assert record["summary"]["missing_hosted_cover"] == 1


def test_the_same_orphan_is_not_missing_cover_when_enough_disk_runs_it(tmp_path):
    status, record, _env = _command(tmp_path, _footprint(1), collected=[*COLLECTED, ORPHAN])
    assert status == 0
    assert record["tests"][ORPHAN]["disposition"] == "run"
    assert record["summary"]["missing_hosted_cover"] == 0


# ---- both arms --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("free", [0, "enough"], ids=["low-disk", "enough-disk"])
def test_both_arms_exclude_the_cluster_list_and_the_credentialed_set_with_no_outcome_and_no_cover(tmp_path, free):
    _status, record, env = _command(tmp_path, _footprint(1) if free == "enough" else free)
    assert record["tests"][CLUSTER_ONLY] == {"disposition": "excluded", "list": "cluster"}
    assert record["tests"][CREDENTIALED] == {"disposition": "excluded", "list": "credentialed"}
    run_node_ids = json.loads(Path(env[fs.PLAN_ENV]).read_text())["not_run"]
    assert CLUSTER_ONLY in run_node_ids and CREDENTIALED in run_node_ids


@pytest.mark.parametrize("free", [0, "enough"], ids=["low-disk", "enough-disk"])
def test_the_unproven_controls_are_recorded_with_their_actual_outcome_or_not_evaluated_and_never_cleared(
    tmp_path, free
):
    outcomes = {UNPROVEN_COMPILE: "failed", UNPROVEN_PLAIN: "skipped", UNPROVEN_H_ONLY: "failed"}
    _status, record, _env = _command(tmp_path, _footprint(1) if free == "enough" else free, outcomes=outcomes)
    tests = record["tests"]
    assert tests[UNPROVEN_PLAIN]["outcome"] == "skipped"
    assert tests[UNPROVEN_H_ONLY]["outcome"] == "failed"
    if free == "enough":
        assert tests[UNPROVEN_COMPILE] == {
            "disposition": "run",
            "session_selected": True,
            "outcome": "failed",
            "unproven": True,
        }
    else:
        assert tests[UNPROVEN_COMPILE]["outcome"] == "not evaluated"
        assert tests[UNPROVEN_COMPILE]["selected_by"] == ["solver-remainder"]
    for node in (UNPROVEN_COMPILE, UNPROVEN_PLAIN, UNPROVEN_H_ONLY):
        assert tests[node]["unproven"] is True
    assert "clear" not in json.dumps(record).lower()


def test_the_record_keeps_selected_evaluated_and_not_evaluated_apart(tmp_path):
    _status, record, _env = _command(tmp_path, 0, outcomes={PLAIN: "failed", UNPROVEN_PLAIN: "skipped"})
    summary = record["summary"]
    # run: PLAIN, UNPROVEN_PLAIN, UNPROVEN_H_ONLY; deselected: three compile_tier items; excluded: C and credentialed
    assert summary["selected"] == 3
    assert summary["evaluated"] == {"passed": 1, "failed": 1, "skipped": 1}
    assert summary["not_evaluated"] == 3
    assert summary["excluded"] == {"cluster": 1, "credentialed": 1}


def test_a_node_the_session_never_reported_is_not_evaluated_and_not_passed(tmp_path):
    def silent(argv, env):
        Path(env[fs.OUTCOMES_ENV]).write_text(json.dumps({"selected": [], "outcomes": {}}))
        return 1

    fs.main(
        ["--free-bytes", str(_footprint(1)), "--record", str(tmp_path / "record.json")],
        collect=_collector(COLLECTED, COMPILE_TIER & set(COLLECTED)),
        run_pytest=silent,
        load=lambda _root, _collect: _partition(),
        checkouts=lambda _root: [Path("/checkout")],
        base_env={},
    )
    record = json.loads((tmp_path / "record.json").read_text())
    assert record["tests"][PLAIN]["outcome"] == "not evaluated"
    assert record["summary"]["evaluated"] == {"passed": 0, "failed": 0, "skipped": 0}


# ---- the passing arm ---------------------------------------------------------------------------------------------


def test_with_enough_disk_the_venue_is_declared_for_the_child_session_only(tmp_path, monkeypatch):
    monkeypatch.delenv(COMPILE_VENUE_ENV, raising=False)
    status, record, env = _command(tmp_path, _footprint(1), base_env=dict(os.environ))
    assert status == 0
    assert env[COMPILE_VENUE_ENV] == "toolchain"
    assert COMPILE_VENUE_ENV not in os.environ
    assert record["venue_declared"] is True
    for node in (REMAINDER_ONLY, HOSTED_COMPILE, UNPROVEN_COMPILE):
        assert record["tests"][node]["disposition"] == "run"


# ---- the partition's inputs -------------------------------------------------------------------------------------


def test_a_catalogue_off_its_bound_digest_is_refused(tmp_path):
    (tmp_path / "tests").mkdir()
    real = (_SCRIPT.parents[1] / fs.CATALOGUE_PATH).read_bytes()
    (tmp_path / fs.CATALOGUE_PATH).write_bytes(real + b"\n")
    with pytest.raises(fs.FullSuiteError, match="bound digest"):
        fs.load_partition(tmp_path, lambda _args: [])


def test_the_command_refuses_and_records_nothing_when_the_partition_is_unreadable(tmp_path):
    def refuse(_root, _collect):
        raise fs.FullSuiteError("off its digest")

    status = fs.main(
        ["--free-bytes", "0", "--record", str(tmp_path / "record.json")],
        collect=lambda _args: [],
        run_pytest=lambda *_a: pytest.fail("no session may start"),
        load=refuse,
        checkouts=lambda _root: [],
        base_env={},
    )
    assert status == fs.EXIT_REFUSED
    assert not (tmp_path / "record.json").exists()


# ---- the child's plugin hooks -----------------------------------------------------------------------------------


def test_the_plugin_hook_deselects_exactly_the_planned_nodes_and_is_inert_without_a_plan(tmp_path, monkeypatch):
    items = [SimpleNamespace(nodeid=n) for n in ("a", "b", "c")]
    dropped = []
    config = SimpleNamespace(hook=SimpleNamespace(pytest_deselected=lambda items: dropped.extend(items)))

    monkeypatch.delenv(fs.PLAN_ENV, raising=False)
    fs.pytest_collection_modifyitems(config, items)
    assert [i.nodeid for i in items] == ["a", "b", "c"]

    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"not_run": ["b"]}))
    monkeypatch.setenv(fs.PLAN_ENV, str(plan))
    fs.pytest_collection_modifyitems(config, items)
    assert [i.nodeid for i in items] == ["a", "c"]
    assert [i.nodeid for i in dropped] == ["b"]


# ---- the session's selection is the plan's alone ------------------------------------------------------------------


def test_an_inherited_pytest_addopts_does_not_reach_the_child_session(tmp_path):
    _status, _record, env = _command(tmp_path, _footprint(1), base_env={"PYTEST_ADDOPTS": "-k plain"})
    assert "PYTEST_ADDOPTS" not in env


def test_extra_pytest_options_are_refused_rather_than_appended(tmp_path):
    with pytest.raises(SystemExit):
        fs.main(["--free-bytes", "0", "-k", "plain", "--record", str(tmp_path / "record.json")])


def test_a_session_that_selects_fewer_nodes_than_planned_is_recorded_as_drift_and_fails(tmp_path):
    status, record, _env = _command(tmp_path, _footprint(1), select=lambda ran: [n for n in ran if n != PLAIN])
    assert status == fs.EXIT_SELECTION_DRIFT
    assert record["selection"]["missing"] == [PLAIN]
    assert record["selection"]["planned"] == record["selection"]["session_selected"] + 1
    assert record["tests"][PLAIN]["session_selected"] is False
    assert record["tests"][PLAIN]["outcome"] == "passed"  # the fake still reported it; drift is the finding


def test_a_session_that_selects_an_unplanned_node_is_recorded_as_drift(tmp_path):
    status, record, _env = _command(tmp_path, _footprint(1), select=lambda ran: [*ran, CLUSTER_ONLY])
    assert status == fs.EXIT_SELECTION_DRIFT
    assert record["selection"]["unplanned"] == [CLUSTER_ONLY]


def test_the_record_distinguishes_the_planned_count_from_the_sessions_actual_selection(tmp_path):
    _status, record, _env = _command(tmp_path, _footprint(1))
    assert record["selection"] == {
        "planned": record["selection"]["session_selected"],
        "session_selected": 6,
        "missing": [],
        "unplanned": [],
    }
    assert all(record["tests"][n]["session_selected"] is True for n in (PLAIN, UNPROVEN_COMPILE))
